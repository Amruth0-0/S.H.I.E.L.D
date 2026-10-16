"""
toxicity_inference.py
=====================
S.H.I.E.L.D. toxicity classifier runtime (stage 2: transcript → toxicity score).

Loads the exported ONNX model (INT8 by default) plus its local tokenizer and
calibration config once, then serves single and batched predictions on CPU.

Inference contract (unchanged from Issue #2, so callers are drop-in compatible):

    ToxicityInference().predict("you are an idiot")
    → {"toxicity_score": 0.97, "censor_flag": True, "label": "toxic", "latency_ms": 9.8}

  - ``toxicity_score``: calibrated P(toxic) in [0, 1] (Platt scaling fitted on validation data).
  - ``censor_flag``:    ``toxicity_score >= censor_threshold`` (β, tuned on validation data).
  - ``label``:          "toxic" when ``toxicity_score >= 0.5``, else "non_toxic".
  - ``latency_ms``:     cleaning + tokenization + model time for this call.

Input text is normalized exactly like the training corpus (Issue #1 ``TextPreprocessor``).

There is no keyword "mock mode": if the model files are missing (for example a
checkout without ``git lfs pull``) construction raises ``ToxicityModelUnavailable``
so the caller can fall back explicitly instead of receiving fake scores.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from shield_models.preprocessing.text_preprocessing import TextPreprocessor
from shield_models.toxicity.metrics import calibrated_probability

logger = logging.getLogger(__name__)

EXPORT_DIR = Path(__file__).resolve().parents[1] / "exported" / "phase2"
DEFAULT_MODEL_CANDIDATES = ("toxicity_model_int8.onnx", "toxicity_model.onnx")
TOKENIZER_DIR_NAME = "toxicity_tokenizer"
CONFIG_NAME = "toxicity_config.json"
TOXICITY_CENSOR_THRESHOLD = 0.60  # β default; toxicity_config.json overrides it after calibration
LABEL_THRESHOLD = 0.50
_LFS_POINTER_PREFIX = b"version https://git-lfs"


class ToxicityModelUnavailable(RuntimeError):
    """Raised when the exported toxicity model, tokenizer or runtime is missing."""


def _is_lfs_pointer(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX


def resolve_model_path(model_path: Optional[Union[str, Path]] = None) -> Path:
    """Return the model to load: the explicit path, else INT8, else FP32."""
    candidates = [Path(model_path)] if model_path else [EXPORT_DIR / n for n in DEFAULT_MODEL_CANDIDATES]
    for candidate in candidates:
        if candidate.exists() and not _is_lfs_pointer(candidate):
            return candidate
    pointers = [str(c) for c in candidates if c.exists()]
    hint = " (only Git LFS pointers found: run `git lfs pull`)" if pointers else ""
    raise ToxicityModelUnavailable(f"No toxicity ONNX model at {[str(c) for c in candidates]}{hint}")


def load_runtime_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        logger.warning("No toxicity config at %s; using uncalibrated softmax and β=%.2f", path, TOXICITY_CENSOR_THRESHOLD)
        return {}
    return json.loads(path.read_text())


class ToxicityInference:
    """CPU runtime for the toxicity classifier.

    Args:
        model_path: ONNX file. Defaults to ``exported/phase2/toxicity_model_int8.onnx``, then FP32.
        censor_threshold: β for ``censor_flag``. Defaults to the calibrated value in
            ``toxicity_config.json`` (0.60 when absent).
        tokenizer_path: Tokenizer directory. Defaults to ``toxicity_tokenizer/`` next to the model.
        config_path: Calibration/runtime config. Defaults to ``toxicity_config.json`` next to the model.
        num_threads: ONNX Runtime intra-op threads. Defaults to ``min(4, cpu_count)``.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        censor_threshold: Optional[float] = None,
        tokenizer_path: Optional[Union[str, Path]] = None,
        config_path: Optional[Union[str, Path]] = None,
        num_threads: Optional[int] = None,
    ) -> None:
        try:
            import onnxruntime as ort  # noqa: PLC0415
            from transformers import AutoTokenizer  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            raise ToxicityModelUnavailable(f"Missing runtime dependency: {exc}") from exc

        self.model_path = resolve_model_path(model_path)
        # Tokenizer and config live next to the model unless given explicitly.
        config = load_runtime_config(Path(config_path) if config_path else self.model_path.parent / CONFIG_NAME)
        self.calibration = config.get("calibration", {"method": "temperature", "temperature": 1.0})
        self.max_length = int(config.get("max_length", 64))
        self.censor_threshold = float(
            censor_threshold if censor_threshold is not None
            else config.get("censor_threshold", TOXICITY_CENSOR_THRESHOLD)
        )

        tokenizer_dir = Path(tokenizer_path) if tokenizer_path else self.model_path.parent / TOKENIZER_DIR_NAME
        if not tokenizer_dir.exists():
            raise ToxicityModelUnavailable(f"No tokenizer directory at {tokenizer_dir}")
        self._tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        # Fast tokenizers are not safe to call from several threads at once.
        self._tokenizer_lock = threading.Lock()

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = num_threads or min(4, os.cpu_count() or 1)
        self._session = ort.InferenceSession(str(self.model_path), options, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}
        # Same normalization as training (lowercase, no punctuation/URLs/mentions).
        self._preprocessor = TextPreprocessor()
        logger.info("ToxicityInference loaded %s (calibration=%s, β=%.2f)", self.model_path,
                    self.calibration, self.censor_threshold)

    # ── Core ──────────────────────────────────────────────────────────────────

    def logits(self, texts: Sequence[str]) -> np.ndarray:
        """Raw (N, 2) logits for a batch of texts (dynamic padding)."""
        if not texts:
            return np.zeros((0, 2), dtype=np.float32)
        with self._tokenizer_lock:
            encoded = self._tokenizer(list(texts), padding=True, truncation=True,
                                      max_length=self.max_length, return_tensors="np")
        feeds = {name: encoded[name].astype(np.int64) for name in self._input_names}
        return self._session.run(["logits"], feeds)[0]

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Calibrated P(toxic) for each text; empty strings score 0.0."""
        texts = self._preprocessor.clean_batch([t if isinstance(t, str) else "" for t in texts])
        scores = np.zeros(len(texts), dtype=np.float64)
        non_empty = [i for i, t in enumerate(texts) if t.strip()]
        if non_empty:
            scores[non_empty] = calibrated_probability(self.logits([texts[i] for i in non_empty]), self.calibration)
        return scores

    # ── Contract ──────────────────────────────────────────────────────────────

    def _result(self, score: float, latency_ms: float) -> Dict[str, Any]:
        return {
            "toxicity_score": round(float(score), 4),
            "censor_flag": bool(score >= self.censor_threshold),
            "label": "toxic" if score >= LABEL_THRESHOLD else "non_toxic",
            "latency_ms": round(latency_ms, 2),
        }

    def predict(self, text: str) -> Dict[str, Any]:
        """Classify one transcript snippet (see module docstring for the output contract)."""
        start = time.perf_counter()
        score = float(self.predict_proba([text])[0])
        return self._result(score, (time.perf_counter() - start) * 1000.0)

    def predict_batch(self, texts: Sequence[str]) -> List[Dict[str, Any]]:
        """Classify several snippets in one model call; ``latency_ms`` is the whole batch."""
        start = time.perf_counter()
        scores = self.predict_proba(texts)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return [self._result(s, latency_ms) for s in scores]

    def warmup(self, runs: int = 3) -> None:
        """Run a few dummy predictions so the first real request is not slow."""
        for _ in range(runs):
            self.predict("warm up the toxicity classifier with a short sentence")

    @classmethod
    def load(cls, model_path: Union[str, Path]) -> "ToxicityInference":
        """Factory constructor mirroring model_card.md usage."""
        return cls(model_path=model_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    infer = ToxicityInference()
    infer.warmup()
    print("Clean text:", infer.predict("hello how are you today"))
    print("Toxic text:", infer.predict("shut up you worthless idiot"))
