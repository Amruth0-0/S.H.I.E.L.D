"""
calibrate_thresholds.py
=======================
Re-calibrate the deployed (INT8) toxicity model and re-tune β and θ on validation data only.

1. Calibration: fit Platt scaling (a·margin + b) on the validation logits (clean + ASR-noised)
   by minimizing NLL. Temperature scaling (b = 0) is fitted too and reported for comparison;
   Platt is deployed because class-weighted training shifts the prior, which a temperature
   alone cannot undo.
2. β (censor threshold): on calibrated, ASR-noised validation probabilities, pick the threshold
   with the best macro F1 among those keeping the false-positive rate ≤ ``--max-fpr`` (5%).
3. θ (fusion threshold for the decision engine's "toxic → mute" rule): the decision engine mutes
   when ``w_e·emotion + w_t·toxicity ≥ θ``. SER only forwards audio when emotion ≥ the SER
   trigger threshold, so θ = w_e·trigger + w_t·β guarantees every snippet the classifier
   censors is muted even at the weakest emotion that reaches it. The previous θ = 0.70 let
   snippets with β ≤ P(toxic) < 0.77 through as "allow" at trigger-level emotion.

The live-style test set is never read here.

Outputs:
  shield_models/exported/phase2/toxicity_calibration.json   full calibration report
  shield_models/exported/phase2/toxicity_config.json        temperature, censor_threshold, fusion θ

Usage:
    python -m shield_models.pipeline.calibrate_thresholds --run-dir shield_models/runs/distilbert
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np

from shield_models.toxicity.metrics import (
    calibrated_probability,
    classification_report,
    expected_calibration_error,
    fit_platt,
    fit_temperature,
    reliability_curve,
    tune_threshold,
)

logger = logging.getLogger(__name__)

EXPORT_DIR = Path("shield_models/exported/phase2")
# Backend defaults (backend/config/settings.py); pass the live values if they change.
SER_TRIGGER_THRESHOLD = 0.60
EMOTION_WEIGHT = 0.40
TOXICITY_WEIGHT = 0.60
PREVIOUS_FUSION_TOXIC_THRESHOLD = 0.70


def load_val(run_dir: Path, prefix: str) -> Dict[str, np.ndarray]:
    labels = np.load(run_dir / "val_labels.npy")
    return {
        "labels": labels,
        "clean": np.load(run_dir / f"{prefix}val_clean_logits.npy"),
        "asr_noisy": np.load(run_dir / f"{prefix}val_asr_noisy_logits.npy"),
    }


def fusion_threshold(beta: float, trigger: float, w_emotion: float, w_toxicity: float) -> float:
    return round(w_emotion * trigger + w_toxicity * beta, 4)


def mute_rate(probs: np.ndarray, labels: np.ndarray, theta: float, beta: float, emotion: float,
              w_emotion: float, w_toxicity: float) -> Dict[str, float]:
    """Share of toxic / clean validation snippets the decision engine would mute at ``emotion``."""
    censored = probs >= beta
    muted = censored & (w_emotion * emotion + w_toxicity * probs >= theta)
    return {"toxic_muted": float(muted[labels == 1].mean()), "clean_muted": float(muted[labels == 0].mean())}


def calibrate(run_dir: Path, export_dir: Path = EXPORT_DIR, max_fpr: float = 0.05,
              trigger: float = SER_TRIGGER_THRESHOLD, w_emotion: float = EMOTION_WEIGHT,
              w_toxicity: float = TOXICITY_WEIGHT, logits_prefix: str = "onnx_int8_") -> Dict:
    val = load_val(run_dir, logits_prefix)
    labels = val["labels"]
    all_logits = np.concatenate([val["clean"], val["asr_noisy"]])
    all_labels = np.concatenate([labels, labels])
    temperature = fit_temperature(all_labels, all_logits)
    platt = fit_platt(all_labels, all_logits)
    methods = {"none": {"method": "temperature", "temperature": 1.0},
               "temperature": {"method": "temperature", "temperature": temperature},
               "platt": platt}

    calibration = {}
    for variant in ("clean", "asr_noisy"):
        calibration[variant] = {
            f"ece_{name}": expected_calibration_error(labels, calibrated_probability(val[variant], params))
            for name, params in methods.items()
        }
        calibration[variant]["reliability_platt"] = reliability_curve(
            labels, calibrated_probability(val[variant], platt))

    noisy_probs = calibrated_probability(val["asr_noisy"], platt)
    beta = tune_threshold(labels, noisy_probs, max_fpr=max_fpr)
    theta = fusion_threshold(beta["threshold"], trigger, w_emotion, w_toxicity)
    decisions = {
        f"emotion_{e:.2f}": {
            "previous_theta": mute_rate(noisy_probs, labels, PREVIOUS_FUSION_TOXIC_THRESHOLD, beta["threshold"],
                                        e, w_emotion, w_toxicity),
            "tuned_theta": mute_rate(noisy_probs, labels, theta, beta["threshold"], e, w_emotion, w_toxicity),
        }
        for e in (trigger, 0.8, 1.0)
    }

    report = {
        "tuned_on": "validation split only (clean + ASR-noised); live-style test set untouched",
        "logits": logits_prefix.rstrip("_") or "pytorch",
        "n_val": int(len(labels)),
        "deployed_calibration": platt,
        "temperature_only": temperature,
        "calibration": calibration,
        "censor_threshold_beta": beta["threshold"],
        "beta_selection": {k: v for k, v in beta.items() if k != "threshold"},
        "beta_at_default_0_60": classification_report(labels, noisy_probs, 0.60),
        "fusion_toxic_threshold_theta": theta,
        "theta_inputs": {"ser_trigger_threshold": trigger, "emotion_weight": w_emotion,
                         "toxicity_weight": w_toxicity, "previous_theta": PREVIOUS_FUSION_TOXIC_THRESHOLD},
        "decision_simulation_val_asr_noisy": decisions,
    }
    (export_dir / "toxicity_calibration.json").write_text(json.dumps(report, indent=2))

    config_path = export_dir / "toxicity_config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    config.update({"calibration": platt, "censor_threshold": beta["threshold"],
                   "fusion_toxic_threshold": theta})
    config_path.write_text(json.dumps(config, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Temperature-scale the toxicity model and tune β / θ.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, default=EXPORT_DIR)
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--ser-trigger", type=float, default=SER_TRIGGER_THRESHOLD)
    parser.add_argument("--emotion-weight", type=float, default=EMOTION_WEIGHT)
    parser.add_argument("--toxicity-weight", type=float, default=TOXICITY_WEIGHT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    report = calibrate(args.run_dir, args.export_dir, args.max_fpr, args.ser_trigger,
                       args.emotion_weight, args.toxicity_weight)
    print(json.dumps({k: report[k] for k in ("deployed_calibration", "censor_threshold_beta",
                                             "fusion_toxic_threshold_theta")}, indent=2))


if __name__ == "__main__":
    main()
