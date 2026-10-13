"""
metrics.py
==========
Classification, calibration and threshold metrics shared by training, export,
calibration and evaluation scripts. Pure NumPy so it runs anywhere.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=-1, keepdims=True)


def toxic_probability(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """P(toxic) from (N, 2) logits."""
    return softmax(logits, temperature)[:, 1]


def classification_report(labels: Sequence[int], probs: Sequence[float], threshold: float = 0.5) -> Dict:
    """Accuracy, per-class and macro F1, FPR/FNR and the confusion matrix at ``threshold``."""
    y = np.asarray(labels, dtype=int)
    pred = (np.asarray(probs) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def f1(tp_: int, fp_: int, fn_: int) -> float:
        denom = 2 * tp_ + fp_ + fn_
        return 2 * tp_ / denom if denom else 0.0

    f1_toxic = f1(tp, fp, fn)
    f1_clean = f1(tn, fn, fp)
    return {
        "n": int(len(y)),
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(len(y), 1),
        "f1_macro": (f1_toxic + f1_clean) / 2,
        "f1_toxic": f1_toxic,
        "f1_non_toxic": f1_clean,
        "precision_toxic": tp / (tp + fp) if tp + fp else 0.0,
        "recall_toxic": tp / (tp + fn) if tp + fn else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def expected_calibration_error(labels: Sequence[int], probs: Sequence[float], n_bins: int = 15) -> float:
    """ECE of P(toxic) against the binary label, equal-width bins."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probs, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def reliability_curve(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> Dict:
    """Per-bin mean confidence, observed toxic rate and count, for calibration plots."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    curve = {"bin_upper": edges[1:].tolist(), "mean_prob": [], "toxic_rate": [], "count": []}
    for b in range(n_bins):
        mask = idx == b
        curve["count"].append(int(mask.sum()))
        curve["mean_prob"].append(float(p[mask].mean()) if mask.any() else None)
        curve["toxic_rate"].append(float(y[mask].mean()) if mask.any() else None)
    return curve


def negative_log_likelihood(labels: Sequence[int], logits: np.ndarray, temperature: float) -> float:
    probs = softmax(logits, temperature)
    y = np.asarray(labels, dtype=int)
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def fit_temperature(labels: Sequence[int], logits: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017): the T minimizing validation NLL."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))
    losses = [negative_log_likelihood(labels, logits, t) for t in grid]
    coarse = float(grid[int(np.argmin(losses))])
    fine = np.linspace(coarse * 0.95, coarse * 1.05, 101)
    return float(fine[int(np.argmin([negative_log_likelihood(labels, logits, t) for t in fine]))])


def logit_margin(logits: np.ndarray) -> np.ndarray:
    """Toxic-minus-clean logit; the single score both calibration methods act on."""
    logits = np.asarray(logits, dtype=np.float64)
    return logits[:, 1] - logits[:, 0]


def fit_platt(labels: Sequence[int], logits: np.ndarray, iterations: int = 100, l2: float = 1e-4) -> Dict:
    """Platt scaling: P(toxic) = sigmoid(a · margin + b), fitted by Newton's method on NLL.

    Unlike temperature scaling (b = 0) it also corrects the prior shift that class-weighted
    training introduces, which otherwise leaves the model over-predicting toxicity.
    """
    z = logit_margin(logits)
    y = np.asarray(labels, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        t = params[0] * z + params[1]
        return float(np.mean(np.logaddexp(0.0, t) - y * t) + 0.5 * l2 * params[0] ** 2)

    params = np.array([1.0, 0.0])
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-(params[0] * z + params[1])))
        w = p * (1.0 - p)
        grad = np.array([np.mean((p - y) * z) + l2 * params[0], np.mean(p - y)])
        hess = np.array([[np.mean(w * z * z) + l2, np.mean(w * z)], [np.mean(w * z), np.mean(w) + 1e-9]])
        step = np.linalg.solve(hess, grad)
        scale, current = 1.0, nll(params)
        while nll(params - scale * step) > current and scale > 1e-6:  # backtracking keeps Newton stable
            scale *= 0.5
        params = params - scale * step
        if np.abs(scale * step).max() < 1e-8:
            break
    a, b = params
    return {"method": "platt", "a": float(a), "b": float(b)}


def calibrated_probability(logits: np.ndarray, calibration: Dict) -> np.ndarray:
    """P(toxic) under a calibration dict: ``{"method": "platt", "a", "b"}`` or temperature."""
    if calibration.get("method") == "platt":
        z = calibration["a"] * logit_margin(logits) + calibration["b"]
        return 1.0 / (1.0 + np.exp(-z))
    return toxic_probability(logits, float(calibration.get("temperature", 1.0)))


def tune_threshold(labels: Sequence[int], probs: Sequence[float], max_fpr: float = 0.05) -> Dict:
    """Pick the threshold with the best macro F1 among those keeping FPR ≤ ``max_fpr``.

    Falls back to the best-F1 threshold overall when no threshold meets the FPR cap.
    """
    candidates = np.round(np.arange(0.05, 0.96, 0.01), 2)
    reports = [classification_report(labels, probs, float(t)) for t in candidates]
    feasible = [r for r in reports if r["false_positive_rate"] <= max_fpr]
    pool = feasible or reports
    best = max(pool, key=lambda r: (r["f1_macro"], -r["threshold"]))
    return {
        "threshold": best["threshold"],
        "max_fpr": max_fpr,
        "fpr_constraint_met": bool(feasible),
        "report": best,
        "sweep": [{"threshold": r["threshold"], "f1_macro": r["f1_macro"],
                   "false_positive_rate": r["false_positive_rate"],
                   "recall_toxic": r["recall_toxic"]} for r in reports],
    }
