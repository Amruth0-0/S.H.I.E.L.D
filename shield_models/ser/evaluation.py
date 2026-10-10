"""
evaluation.py
=============
Shared SER v2 evaluation helpers (numpy + onnxruntime only, no torch).

Used by ``calibrate_thresholds.py`` and ``eval_windows.py``. Scores always
come from the exported ONNX file, so they are the numbers the backend sees.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from shield_models.preprocessing.ser_datasets import LABELS, Clip

TRIGGER_EMOTIONS = ("angry", "disgust", "fearful")
TRIGGER_INDICES = tuple(LABELS.index(e) for e in TRIGGER_EMOTIONS)
ANGRY_INDEX = LABELS.index("angry")

# Paths that must never be used for fitting temperatures or thresholds.
FROZEN_TEST_DIRS = ("live_eval", "live_eval_mutox", "sources")


class OnnxSER:
    """Minimal ORT runner for a full SER v2 graph (raw audio → logits)."""

    def __init__(self, model_path: Path, threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.path = Path(model_path)
        self.session = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def logits(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(1, -1)
        return self.session.run(None, {self.input_name: x})[0][0].astype(np.float64)


# ─── Guards ───────────────────────────────────────────────────────────────────

def assert_tuning_split(clips: Sequence[Clip], split: str) -> None:
    """Refuse to tune on anything but the validation split or on the frozen live test set."""
    if split != "val":
        raise ValueError(f"Calibration must use the validation split, not '{split}'.")
    for c in clips:
        if c.split != "val":
            raise ValueError(f"{c.path} is in split '{c.split}', not 'val'.")
        parts = set(Path(c.path).parts)
        if parts & set(FROZEN_TEST_DIRS):
            raise ValueError(f"{c.path} is in the frozen live test set; never tune on it.")


# ─── Probabilities and metrics ────────────────────────────────────────────────

def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    p = softmax(logits, temperature)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, None))))


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    bounds: Tuple[float, float] = (0.05, 10.0)) -> float:
    """Temperature minimising validation NLL (bounded search over log T)."""
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(lambda lt: nll(logits, labels, float(np.exp(lt))),
                          bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded",
                          options={"xatol": 1e-4})
    return float(np.exp(res.x))


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-1 prediction."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def trigger_scores(probs: np.ndarray, indices: Iterable[int] = TRIGGER_INDICES) -> np.ndarray:
    """``max P(angry, disgust, fearful)`` per row — the live trigger score."""
    return probs[:, list(indices)].max(axis=1)


def binary_prf(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    tp = float(np.sum(pred & truth))
    fp = float(np.sum(pred & ~truth))
    fn = float(np.sum(~pred & truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "positive_rate": float(np.mean(pred)) if len(pred) else 0.0}


THRESHOLD_GRID = tuple(round(t, 2) for t in np.arange(0.05, 0.951, 0.05))


def choose_threshold(scores: np.ndarray, truth: np.ndarray,
                     grid: Sequence[float] = THRESHOLD_GRID, tol: float = 0.005) -> Dict[str, object]:
    """Highest grid threshold whose F1 is within ``tol`` of the best F1.

    Preferring the highest near-optimal threshold keeps the ASR trigger rate
    (and CPU cost) down at no measurable F1 cost on validation.
    """
    truth = np.asarray(truth, dtype=bool)
    curve = [{"threshold": float(t), **binary_prf(scores >= t, truth)} for t in grid]
    best = max(c["f1"] for c in curve)
    chosen = max((c for c in curve if c["f1"] >= best - tol), key=lambda c: c["threshold"])
    return {"threshold": chosen["threshold"], "best_f1": best, "chosen": chosen,
            "rule": f"highest threshold with F1 >= best - {tol}", "curve": curve}


def macro_f1(pred: np.ndarray, labels: np.ndarray, n_classes: int = len(LABELS)) -> float:
    f1s = []
    for k in range(n_classes):
        if not np.any(labels == k) and not np.any(pred == k):
            continue
        f1s.append(binary_prf(pred == k, labels == k)["f1"])
    return float(np.mean(f1s)) if f1s else 0.0


def label_indices(clips: Sequence[Clip]) -> np.ndarray:
    return np.array([LABELS.index(c.label) for c in clips], dtype=np.int64)


def subsample(clips: Sequence[Clip], max_clips: Optional[int], seed: int = 0) -> List[Clip]:
    """Deterministic stratified subsample (per corpus × label) of at most ``max_clips``."""
    clips = list(clips)
    if not max_clips or len(clips) <= max_clips:
        return clips
    rng = np.random.default_rng(seed)
    groups: Dict[Tuple[str, str], List[Clip]] = {}
    for c in clips:
        groups.setdefault((c.corpus, c.label), []).append(c)
    frac = max_clips / len(clips)
    out: List[Clip] = []
    for key in sorted(groups):
        g = groups[key]
        k = max(1, int(round(len(g) * frac)))
        out.extend(g[i] for i in sorted(rng.choice(len(g), size=min(k, len(g)), replace=False)))
    return sorted(out, key=lambda c: c.path)
