"""
ser_inference.py
================
S.H.I.E.L.D. Speech Emotion Recognition (SER) Production Inference Wrapper.

Follows S.H.I.E.L.D. ML Inference Template (.superpowers/templates/ml-inference-model.md).

Model (SER v2)
─────────────
One self-contained ONNX graph per head variant and precision:

    raw 16 kHz float32 audio ──► ser_w2v_full_int8.onnx          (variant "whole", default; fp32: ser_w2v_full.onnx)
                                 ser_w2v_short_full_int8.onnx    (variant "short")
                                 ser_w2v_binary_full_int8.onnx   (variant "binary")
        [wav2vec2-base layer 3 ─► mean+std pool ─► z-normalise ─► MLP head]
    ──► 7 logits (2 for "binary") ──► logits / T ──► softmax

Both variants share the frozen backbone and recipe (``train_ser.py``); "whole"
was trained on whole clips only, "short" also on 0.5–1 s crops.  "short" is
better on short validation windows but fires on far more calm speech on the
live test set, so it is not the default (decisions.md D17).  Each variant has its own
metadata (``ser_w2v_short_meta.json`` / ``ser_w2v_meta.json``).

"binary" is the aggression gate of decisions.md D24: the same backbone with a
two-output head (``non_aggressive`` / ``aggressive``), trained on RAVDESS, TESS
and CREMA-D.  Its metadata lists ``trigger_labels: ["aggressive"]``, so the
trigger score is P(aggressive) instead of max P(angry, disgust, fearful).

No Hugging Face download is needed; the backbone is inside the ONNX file.

``T`` is the temperature of a calibration condition in the metadata. The
default is the condition ``anger_threshold`` was tuned at
(``meta["anger_threshold_condition"]`` = "degraded", T = 1.0): the live
module cannot tell clean from degraded audio, and the threshold is only
valid at the temperature it was chosen with.

The trigger is emotion-aware: it fires when the probability of any
aggression-related label (``meta["trigger_labels"]``, by default angry,
disgust, fearful) reaches ``anger_threshold``, not when *any* label is confident.

There is no mock fallback: missing weights, Git LFS pointers or a missing
onnxruntime raise :class:`ModelUnavailableError` at construction time.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from shield_models.inference.artifacts import (
    EXPORTED_DIR,
    ModelUnavailableError,
    first_real_weights,
    require_weights,
)

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ORT_AVAILABLE = False


# Exported heads by variant (resolved at construction, INT8 first, then FP32):
#   whole — trained on whole clips only (the first SER v2 release), default
#   short — also trained on 0.5–1 s crops (train_ser --crop-copies 4); see D17
SHORT_MODEL_PATH = EXPORTED_DIR / "ser_w2v_short_full_int8.onnx"
SHORT_META_PATH = EXPORTED_DIR / "ser_w2v_short_meta.json"
WHOLE_MODEL_PATH = EXPORTED_DIR / "ser_w2v_full_int8.onnx"
WHOLE_FALLBACK_PATH = EXPORTED_DIR / "ser_w2v_full.onnx"
WHOLE_META_PATH = EXPORTED_DIR / "ser_w2v_meta.json"
#   binary — two-class aggression gate, also trained on CREMA-D; see D24
BINARY_MODEL_PATH = EXPORTED_DIR / "ser_w2v_binary_full_int8.onnx"
BINARY_META_PATH = EXPORTED_DIR / "ser_w2v_binary_meta.json"
MODEL_VARIANTS = ("whole", "short", "binary")
DEFAULT_VARIANT = "whole"

SAMPLE_RATE = 16_000
# 0.1 s. Shorter input yields too few wav2vec2 frames for mean+std pooling
# (a single frame gives a NaN std; < 400 samples fails in the conv front-end).
MIN_SAMPLES = 1_600

# Emotions whose probability drives the moderation trigger.
TRIGGER_EMOTIONS = ("angry", "disgust", "fearful")

PathLike = Union[str, Path]


def variant_files(variant: str) -> Tuple[List[Path], Path]:
    """Weight candidates and metadata path of a head variant."""
    if variant == "short":
        return [SHORT_MODEL_PATH], SHORT_META_PATH
    if variant == "binary":
        return [BINARY_MODEL_PATH], BINARY_META_PATH
    if variant == "whole":
        return [WHOLE_MODEL_PATH, WHOLE_FALLBACK_PATH], WHOLE_META_PATH
    raise ValueError(f"Unknown SER model variant '{variant}'; use one of {list(MODEL_VARIANTS)}.")


class SERInference:
    """Production runtime wrapper for Speech Emotion Recognition (SER v2).

    Args:
        model_path: Single-file SER ONNX (raw audio → logits). Overrides
            ``variant``'s weights.
        meta_path: JSON metadata (labels, temperatures, anger_threshold).
            Defaults to ``variant``'s metadata.
        variant: ``"whole"`` (default), ``"short"`` or ``"binary"``; see ``MODEL_VARIANTS``.
        trigger_threshold: Aggression probability needed to trigger. Defaults
            to the calibrated ``anger_threshold`` from the metadata.
        temperature_condition: Key into ``meta["temperature"]``. Defaults to
            ``meta["anger_threshold_condition"]``, the condition the threshold
            was tuned at.

    Raises:
        ModelUnavailableError: weights, metadata or onnxruntime are missing.
        ValueError: unknown variant or temperature condition.
    """

    def __init__(
        self,
        model_path: Optional[PathLike] = None,
        meta_path: Optional[PathLike] = None,
        trigger_threshold: Optional[float] = None,
        temperature_condition: Optional[str] = None,
        variant: str = DEFAULT_VARIANT,
    ) -> None:
        if not _ORT_AVAILABLE:
            raise ModelUnavailableError("onnxruntime is not installed; SER cannot run.")

        candidates, default_meta = variant_files(variant)
        self.variant = variant
        if model_path is None:
            self.model_path = first_real_weights(candidates)
        else:
            self.model_path = require_weights(Path(model_path))

        meta_file = Path(meta_path or default_meta)
        if not meta_file.is_file():
            raise ModelUnavailableError(f"SER metadata not found: {meta_file}")
        self.meta: Dict[str, Any] = json.loads(meta_file.read_text())

        self.emotions = list(self.meta["labels"])
        threshold_condition = self.meta.get("anger_threshold_condition")
        condition = temperature_condition or threshold_condition
        temperatures = self.meta.get("temperature", {})
        if condition not in temperatures:
            raise ValueError(
                f"Unknown temperature condition '{condition}'; expected one of {sorted(temperatures)}."
            )
        self.temperature_condition = condition
        self.temperature = float(temperatures[condition])
        self.trigger_threshold = float(
            trigger_threshold if trigger_threshold is not None else self.meta["anger_threshold"]
        )
        if trigger_threshold is None and condition != threshold_condition:
            logger.warning(
                "SER runs at T(%s)=%.3f but anger_threshold=%.2f was tuned at T(%s); "
                "the trigger rate will differ from the calibrated one.",
                condition, self.temperature, self.trigger_threshold, threshold_condition,
            )
        self.trigger_labels = tuple(self.meta.get("trigger_labels", TRIGGER_EMOTIONS))
        self._trigger_indices = [self.emotions.index(e) for e in self.trigger_labels if e in self.emotions]
        if not self._trigger_indices:
            raise ModelUnavailableError(
                f"None of the trigger labels {list(self.trigger_labels)} is in {self.emotions}."
            )

        self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        num_logits = self._session.get_outputs()[0].shape[-1]
        if num_logits != len(self.emotions):
            raise ModelUnavailableError(
                f"{self.model_path.name} outputs {num_logits} logits but the metadata lists "
                f"{len(self.emotions)} labels."
            )

        # The first ORT run allocates buffers; keep that cost off the first live chunk.
        self._logits(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

        logger.info(
            "SERInference ready: %s T(%s)=%.3f trigger=%.2f on %s",
            self.model_path.name, condition, self.temperature, self.trigger_threshold, self.trigger_labels,
        )

    def predict(self, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Dict[str, Any]:
        """Classify the emotion of a mono waveform.

        Args:
            waveform: 1-D float waveform in [-1, 1] (int16 PCM is rescaled),
                at least ``MIN_SAMPLES`` long.
            sample_rate: Sampling rate in Hz (the model requires 16 000).

        Returns:
            Dict containing:
              - ``'emotion'`` / ``'confidence'``: Top-1 label and probability.
              - ``'trigger_emotion'`` / ``'trigger_score'``: Most likely
                aggression-related emotion and its probability.
              - ``'trigger_flag'``: ``trigger_score >= trigger_threshold``.
              - ``'scores'``: Probability per label.
              - ``'latency_ms'``: Model + post-processing time.

        Raises:
            ValueError: wrong shape, sample rate, or fewer than ``MIN_SAMPLES``.
            RuntimeError: the model produced non-finite logits.
        """
        waveform = np.asarray(waveform)
        if waveform.ndim != 1:
            raise ValueError("waveform must be a 1-D array.")
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz.")
        if waveform.shape[0] < MIN_SAMPLES:
            raise ValueError(f"waveform has {waveform.shape[0]} samples; SER needs >= {MIN_SAMPLES}.")
        if np.issubdtype(waveform.dtype, np.integer):
            waveform = waveform.astype(np.float32) / 32768.0

        start = time.perf_counter()
        result = self.predict_logits(self._logits(waveform.astype(np.float32)))
        result["latency_ms"] = round((time.perf_counter() - start) * 1000.0, 2)
        return result

    def predict_logits(self, logits: np.ndarray) -> Dict[str, Any]:
        """Turn raw model logits (shape ``(len(emotions),)``) into a prediction dict."""
        logits = np.asarray(logits, dtype=np.float64).reshape(-1)
        if logits.shape[0] != len(self.emotions):
            raise ValueError(f"Expected {len(self.emotions)} logits, got {logits.shape[0]}.")
        if not np.all(np.isfinite(logits)):
            raise RuntimeError("SER model produced non-finite logits.")

        probs = self._softmax(logits / self.temperature)
        top_idx = int(np.argmax(probs))
        trigger_idx = max(self._trigger_indices, key=lambda i: probs[i])
        trigger_score = float(probs[trigger_idx])

        return {
            "emotion": self.emotions[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "trigger_emotion": self.emotions[trigger_idx],
            "trigger_score": round(trigger_score, 4),
            "trigger_flag": bool(trigger_score >= self.trigger_threshold),
            "scores": {label: round(float(p), 4) for label, p in zip(self.emotions, probs)},
            "latency_ms": 0.0,
        }

    def _logits(self, waveform: np.ndarray) -> np.ndarray:
        """Run the ONNX graph on one float32 waveform; returns ``(len(emotions),)`` logits."""
        return self._session.run(None, {self._input_name: waveform[np.newaxis, :]})[0][0]

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp_l = np.exp(logits - np.max(logits))
        return exp_l / np.sum(exp_l)

    @classmethod
    def load(cls, model_path: PathLike) -> "SERInference":
        """Factory constructor mirroring model_card.md usage."""
        return cls(model_path=model_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    infer = SERInference()
    print("Result:", infer.predict(np.random.randn(SAMPLE_RATE // 2).astype(np.float32) * 0.1))
