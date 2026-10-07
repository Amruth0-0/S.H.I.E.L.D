"""
ser_inference.py
================
S.H.I.E.L.D. Speech Emotion Recognition (SER) Production Inference Wrapper.

Follows S.H.I.E.L.D. ML Inference Template (.superpowers/templates/ml-inference-model.md).

Model (SER v2, see ``exported/ser_w2v_meta.json``)
──────────────────────────────────────────────────
    waveform (16 kHz) ──► wav2vec2-base layer 3 ──► mean+std pool (1536-d)
                      ──► z-normalise (ser_w2v_norm_mean/std.npy)
                      ──► ser_w2v_mlp_int8.onnx ──► logits / T ──► softmax

``T`` is the calibrated temperature for the chosen condition ("clean" by
default). The trigger is emotion-aware: it fires when the probability of any
aggression-related emotion (angry, disgust, fearful) reaches
``anger_threshold``, not when *any* emotion is confident.

There is no mock fallback: missing weights or dependencies raise
:class:`ModelUnavailableError` at construction time.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import numpy as np

from shield_models.inference.artifacts import EXPORTED_DIR, ModelUnavailableError, require_weights

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ORT_AVAILABLE = False


DEFAULT_MODEL_PATH = EXPORTED_DIR / "ser_w2v_mlp_int8.onnx"
DEFAULT_META_PATH = EXPORTED_DIR / "ser_w2v_meta.json"
DEFAULT_NORM_MEAN_PATH = EXPORTED_DIR / "ser_w2v_norm_mean.npy"
DEFAULT_NORM_STD_PATH = EXPORTED_DIR / "ser_w2v_norm_std.npy"

# Emotions whose probability drives the moderation trigger.
TRIGGER_EMOTIONS = ("angry", "disgust", "fearful")

FeatureExtractor = Callable[[np.ndarray, int], np.ndarray]
PathLike = Union[str, Path]


class SERInference:
    """Production runtime wrapper for Speech Emotion Recognition (SER v2).

    Args:
        model_path: ONNX classifier head. Defaults to ``ser_w2v_mlp_int8.onnx``.
        meta_path: JSON metadata (labels, temperature, anger_threshold, backbone).
        norm_mean_path / norm_std_path: Embedding normalisation statistics.
        feature_extractor: Callable ``(waveform, sample_rate) -> embedding``.
            Defaults to the wav2vec2 layer extractor described in the metadata.
        trigger_threshold: Aggression probability needed to trigger. Defaults
            to the calibrated ``anger_threshold`` from the metadata.
        temperature_condition: Key into ``meta["temperature"]``.

    Raises:
        ModelUnavailableError: weights, metadata or dependencies are missing.
    """

    def __init__(
        self,
        model_path: Optional[PathLike] = None,
        meta_path: Optional[PathLike] = None,
        norm_mean_path: Optional[PathLike] = None,
        norm_std_path: Optional[PathLike] = None,
        feature_extractor: Optional[FeatureExtractor] = None,
        trigger_threshold: Optional[float] = None,
        temperature_condition: str = "clean",
    ) -> None:
        if not _ORT_AVAILABLE:
            raise ModelUnavailableError("onnxruntime is not installed; SER cannot run.")

        self.model_path = require_weights(Path(model_path or DEFAULT_MODEL_PATH))
        meta_file = Path(meta_path or DEFAULT_META_PATH)
        if not meta_file.is_file():
            raise ModelUnavailableError(f"SER metadata not found: {meta_file}")
        self.meta: Dict[str, Any] = json.loads(meta_file.read_text())

        self.emotions = list(self.meta["labels"])
        temperatures = self.meta.get("temperature", {})
        if temperature_condition not in temperatures:
            raise ValueError(
                f"Unknown temperature condition '{temperature_condition}'; "
                f"expected one of {sorted(temperatures)}."
            )
        self.temperature = float(temperatures[temperature_condition])
        self.trigger_threshold = float(
            trigger_threshold if trigger_threshold is not None else self.meta["anger_threshold"]
        )
        self._trigger_indices = [self.emotions.index(e) for e in TRIGGER_EMOTIONS if e in self.emotions]

        self._norm_mean = self._load_stats(norm_mean_path or DEFAULT_NORM_MEAN_PATH)
        self._norm_std = self._load_stats(norm_std_path or DEFAULT_NORM_STD_PATH)

        self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        head_input = self._session.get_inputs()[0]
        self._input_name = head_input.name
        self.embedding_dim = int(head_input.shape[-1])
        if self._norm_mean.shape[0] != self.embedding_dim or self._norm_std.shape[0] != self.embedding_dim:
            raise ModelUnavailableError(
                f"Normalisation stats do not match the {self.embedding_dim}-d SER head input."
            )

        if feature_extractor is None:
            from shield_models.inference.wav2vec2_features import Wav2Vec2LayerFeatureExtractor

            feature_extractor = Wav2Vec2LayerFeatureExtractor(
                backbone=self.meta["backbone"], layer=int(self.meta["layer"])
            )
        self._feature_extractor = feature_extractor

        logger.info(
            "SERInference ready: head=%s T=%.3f trigger=%.2f on %s",
            self.model_path.name, self.temperature, self.trigger_threshold, TRIGGER_EMOTIONS,
        )

    @staticmethod
    def _load_stats(path: PathLike) -> np.ndarray:
        path = Path(path)
        if not path.is_file():
            raise ModelUnavailableError(f"SER normalisation stats not found: {path}")
        return np.load(path).astype(np.float32).reshape(-1)

    def predict(self, waveform: np.ndarray, sample_rate: int = 16_000) -> Dict[str, Any]:
        """Classify the emotion of a mono waveform.

        Args:
            waveform: 1-D float waveform in [-1, 1] (int16 PCM is rescaled).
            sample_rate: Sampling rate in Hz (the backbone requires 16 000).

        Returns:
            Dict containing:
              - ``'emotion'`` / ``'confidence'``: Top-1 label and probability.
              - ``'trigger_emotion'`` / ``'trigger_score'``: Most likely
                aggression-related emotion and its probability.
              - ``'trigger_flag'``: ``trigger_score >= trigger_threshold``.
              - ``'scores'``: Probability per label.
              - ``'latency_ms'``: Feature extraction + classification time.
        """
        waveform = np.asarray(waveform)
        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError("waveform must be a non-empty 1-D array.")
        if waveform.dtype == np.int16:
            waveform = waveform.astype(np.float32) / 32768.0

        start = time.perf_counter()
        embedding = self._feature_extractor(waveform.astype(np.float32), sample_rate)
        result = self.predict_embedding(embedding)
        result["latency_ms"] = round((time.perf_counter() - start) * 1000.0, 2)
        return result

    def predict_embedding(self, embedding: np.ndarray) -> Dict[str, Any]:
        """Classify a pre-computed pooled embedding (shape ``(embedding_dim,)``)."""
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if embedding.shape[0] != self.embedding_dim:
            raise ValueError(f"Expected a {self.embedding_dim}-d embedding, got {embedding.shape[0]}.")

        normalised = (embedding - self._norm_mean) / self._norm_std
        logits = self._session.run(None, {self._input_name: normalised[np.newaxis, :]})[0][0]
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
    print("Result:", infer.predict(np.random.randn(16_000 * 3).astype(np.float32) * 0.1))
