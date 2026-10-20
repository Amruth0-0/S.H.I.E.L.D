"""
toxicity_inference.py
=====================
S.H.I.E.L.D. Toxicity Classification Production Inference Wrapper.

Follows S.H.I.E.L.D. ML Inference Template (.superpowers/templates/ml-inference-model.md).
Scores text transcripts with the exported DistilBERT classifier via ONNX Runtime.

There is no mock fallback: missing weights, tokenizer or dependencies raise
:class:`ModelUnavailableError` at construction time.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from shield_models.inference.artifacts import (
    EXPORTED_DIR,
    ModelUnavailableError,
    first_real_weights,
    require_weights,
)
from shield_models.model_cache import resolve_tokenizer
from shield_models.pipeline.thresholds import load_thresholds

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ORT_AVAILABLE = False

try:
    from transformers import AutoTokenizer
    _TRANSFORMERS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TRANSFORMERS_AVAILABLE = False


TOXICITY_CENSOR_THRESHOLD = 0.60  # Default threshold for censoring decision
MAX_SEQUENCE_LENGTH = 128         # Fixed-shape graphs take [1, 128]; dynamic ones truncate here

# Exported models by variant; within a variant, quantized INT8 first, then FP32.
#   spoken — fine-tuned on MuTox natural speech + Jigsaw (train_toxicity.py), default
#   spoken_v2 — recall-oriented re-train of spoken (focal loss, toxic oversampling,
#               counterfactual identity-term swaps, recall-first operating point; dynamic
#               input shape; D18), opt-in
#   jigsaw — the original Jigsaw-only release
MODEL_VARIANTS = {
    "spoken": (
        EXPORTED_DIR / "toxicity_spoken_int8.onnx",
        EXPORTED_DIR / "toxicity_spoken.onnx",
    ),
    "spoken_v2": (
        EXPORTED_DIR / "toxicity_spoken_v2_int8.onnx",
    ),
    "jigsaw": (
        EXPORTED_DIR / "toxicity_model_int8.onnx",
        EXPORTED_DIR / "toxicity_model.onnx",
    ),
}
DEFAULT_VARIANT = "spoken"
DEFAULT_MODEL_CANDIDATES = MODEL_VARIANTS[DEFAULT_VARIANT]


class ToxicityInference:
    """Production runtime wrapper for Toxicity Classification.

    Args:
        model_path: Path to an ONNX model. Overrides ``variant``.
        variant: Key of ``MODEL_VARIANTS`` (``"spoken"``, ``"spoken_v2"`` or ``"jigsaw"``);
            the first real file of that variant is loaded.
        censor_threshold: Score at or above which ``censor_flag`` is set.
        tokenizer_name: Hugging Face tokenizer matching the exported model.
            Loaded from the local model cache when present (see
            :mod:`shield_models.model_cache`), else from the Hub.
        models_cache_dir: Model cache directory; ``None`` uses
            ``$SHIELD_MODELS_CACHE_DIR`` or ``<repo>/models_cache``.
        thresholds_path: Calibrated ``thresholds.json``; its
            ``toxicity_temperature`` scales logits (T=1.0 when missing).

    Raises:
        ModelUnavailableError: weights, tokenizer or dependencies are missing.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        censor_threshold: float = TOXICITY_CENSOR_THRESHOLD,
        tokenizer_name: str = "distilbert-base-uncased",
        thresholds_path: Optional[Union[str, Path]] = None,
        models_cache_dir: Optional[Union[str, Path]] = None,
        variant: str = DEFAULT_VARIANT,
    ) -> None:
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown toxicity model variant '{variant}'; use one of {sorted(MODEL_VARIANTS)}.")
        if not _ORT_AVAILABLE:
            raise ModelUnavailableError("onnxruntime is not installed; toxicity model cannot run.")
        if not _TRANSFORMERS_AVAILABLE:
            raise ModelUnavailableError("transformers is not installed; cannot tokenize input.")

        self.censor_threshold = censor_threshold
        self.thresholds = load_thresholds(
            thresholds_path if thresholds_path is not None else EXPORTED_DIR / "thresholds.json"
        )
        self.temperature = self.thresholds["toxicity_temperature"]
        self.model_path = (
            require_weights(Path(model_path)) if model_path is not None
            else first_real_weights(MODEL_VARIANTS[variant])
        )

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(resolve_tokenizer(tokenizer_name, models_cache_dir))
        except Exception as exc:  # noqa: BLE001 — network / cache errors
            raise ModelUnavailableError(f"Could not load tokenizer '{tokenizer_name}': {exc}") from exc

        self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        # A graph exported with a symbolic sequence axis (spoken_v2) is fed unpadded tokens.
        self.dynamic_length = not isinstance(self._session.get_inputs()[0].shape[-1], int)
        logger.info("ToxicityInference ready: %s (%s length)", self.model_path.name,
                    "dynamic" if self.dynamic_length else f"fixed {MAX_SEQUENCE_LENGTH}")

    def predict(self, text: str) -> Dict[str, Any]:
        """Classify text for harmful or toxic content.

        Args:
            text: Transcribed speech or comment string.

        Returns:
            Dict containing:
              - ``'toxicity_score'``: Probability of the toxic class (0.0–1.0).
              - ``'censor_flag'``: True if toxicity_score >= censor_threshold.
              - ``'label'``: String 'toxic' or 'safe'.
              - ``'latency_ms'``: Inference duration in milliseconds.
        """
        start_time = time.perf_counter()
        score = self._run_inference(text)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "toxicity_score": round(float(score), 4),
            "censor_flag": bool(score >= self.censor_threshold),
            "label": "toxic" if score >= 0.50 else "safe",
            "latency_ms": round(elapsed_ms, 2),
        }

    def _run_inference(self, text: str) -> float:
        """Tokenize and run the ONNX graph; returns temperature-scaled P(toxic)."""
        encoded = self._tokenizer(
            text,
            return_tensors="np",
            padding="longest" if self.dynamic_length else "max_length",
            max_length=MAX_SEQUENCE_LENGTH,
            truncation=True,
        )
        input_ids = encoded["input_ids"].astype(np.int64)
        attention_mask = encoded["attention_mask"].astype(np.int64)

        inputs = {
            meta.name: attention_mask if "mask" in meta.name else input_ids
            for meta in self._session.get_inputs()
        }
        logits = self._session.run(None, inputs)[0][0]
        if len(logits) == 2:
            return float(self._softmax(logits / self.temperature)[1])
        return float(self._sigmoid(logits[0] / self.temperature))

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp_l = np.exp(logits - np.max(logits))
        return exp_l / np.sum(exp_l)

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + np.exp(-x))

    @classmethod
    def load(cls, model_path: Union[str, Path]) -> "ToxicityInference":
        """Factory constructor mirroring model_card.md usage."""
        return cls(model_path=model_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    infer = ToxicityInference()
    print("Clean text:", infer.predict("Hello, how are you today?"))
    print("Toxic text:", infer.predict("I hate you, this is disgusting and garbage!"))
