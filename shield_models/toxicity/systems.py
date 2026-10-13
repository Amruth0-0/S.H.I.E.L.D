"""
systems.py
==========
Uniform scoring interface over the two toxicity systems being compared:

  phase1   the Issue #2 runtime and INT8 model exactly as they shipped (frozen copies in
           ``live_eval/phase1_baseline/``). Without the LFS model it silently runs its keyword
           "mock mode", which is what a checkout without ``git lfs pull`` actually served;
           ``mode`` records which one ran (it also needs network access for its tokenizer).
  rebuilt  the Phase 2 runtime (``shield_models.toxicity.phase2_inference``).

Both are called through ``score(texts)`` → (P(toxic) array, per-text latency ms array).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np

PHASE1_DIR = Path(__file__).resolve().parents[1] / "live_eval" / "phase1_baseline"
PHASE1_THRESHOLD = 0.60
SYSTEMS = ("phase1", "rebuilt")


@dataclass
class ToxicitySystem:
    name: str
    threshold: float
    mode: str
    engine: Any
    _score_one: Callable[[str], float]

    def score(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Score texts one at a time, as the live pipeline does, timing each call."""
        scores, latencies = [], []
        for text in texts:
            start = time.perf_counter()
            scores.append(self._score_one(text))
            latencies.append((time.perf_counter() - start) * 1000.0)
        return np.asarray(scores, dtype=float), np.asarray(latencies, dtype=float)


def load_phase1() -> ToxicitySystem:
    from shield_models.live_eval.phase1_baseline.toxicity_inference import ToxicityInference  # noqa: PLC0415

    engine = ToxicityInference(model_path=PHASE1_DIR / "toxicity_model_int8.onnx")
    if engine.is_mock_mode:
        mode = "keyword_mock"
    else:  # without its Hugging Face tokenizer Phase 1 feeds constant input ids
        mode = "onnx_int8" if engine._tokenizer is not None else "onnx_int8_without_tokenizer"
    return ToxicitySystem("phase1", PHASE1_THRESHOLD, mode, engine,
                          lambda text: float(engine.predict(text)["toxicity_score"]))


def load_rebuilt(model_path: Optional[str] = None) -> ToxicitySystem:
    from shield_models.toxicity.phase2_inference import ToxicityInference  # noqa: PLC0415

    engine = ToxicityInference(model_path=model_path)
    engine.warmup()
    return ToxicitySystem("rebuilt", engine.censor_threshold, Path(engine.model_path).name, engine,
                          lambda text: float(engine.predict_proba([text])[0]))


def load_system(name: str, model_path: Optional[str] = None) -> ToxicitySystem:
    if name == "phase1":
        return load_phase1()
    if name == "rebuilt":
        return load_rebuilt(model_path)
    raise ValueError(f"Unknown system {name!r}; expected one of {SYSTEMS}")
