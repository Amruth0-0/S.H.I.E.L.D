"""
evaluate_toxicity.py
====================
Write ``shield_models/exported/phase2/toxicity_evaluation.json`` for the deployed toxicity model.

All test metrics come from the INT8 ONNX model's logits (written by ``export_onnx.py``),
calibrated with the Platt parameters from ``calibrate_thresholds.py``. They are reported at the
tuned censor threshold β and at 0.5, on clean and on ASR-noised test text, overall and per
source corpus. Acceptance targets from the issue are checked explicitly.

Usage:
    python -m shield_models.toxicity.evaluate_toxicity --run-dir shield_models/runs/distilbert
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from shield_models.toxicity.metrics import (
    calibrated_probability,
    classification_report,
    expected_calibration_error,
    reliability_curve,
    toxic_probability,
)

EXPORT_DIR = Path("shield_models/exported/phase2")
TARGETS = {"f1_macro": 0.80, "accuracy": 0.90, "int8_size_mb": 70.0, "int8_f1_drop": 0.01}


def score_variant(labels: np.ndarray, sources: pd.Series, logits: np.ndarray, calibration: Dict,
                  beta: float) -> Dict:
    probs = calibrated_probability(logits, calibration)
    return {
        "at_beta": classification_report(labels, probs, beta),
        "at_0_5": classification_report(labels, probs, 0.5),
        "ece_uncalibrated": expected_calibration_error(labels, toxic_probability(logits)),
        "ece_calibrated": expected_calibration_error(labels, probs),
        "reliability_calibrated": reliability_curve(labels, probs),
        "per_source_at_beta": {
            src: classification_report(labels[mask], probs[mask], beta)
            for src in sorted(sources.unique()) for mask in [(sources == src).to_numpy()]
        },
    }


def evaluate(run_dir: Path, export_dir: Path = EXPORT_DIR) -> Dict:
    results = json.loads((run_dir / "results.json").read_text())
    export_report = json.loads((export_dir / "toxicity_export_report.json").read_text())
    calibration = json.loads((export_dir / "toxicity_calibration.json").read_text())
    deployed = calibration["deployed_calibration"]
    beta = calibration["censor_threshold_beta"]

    test_df = pd.read_csv(Path(results["config"]["data_dir"]) / "test.csv", keep_default_na=False)
    labels = np.load(run_dir / "test_labels.npy")
    test = {
        variant: score_variant(labels, test_df["source"], np.load(run_dir / f"onnx_int8_test_{variant}_logits.npy"),
                               deployed, beta)
        for variant in ("clean", "asr_noisy")
    }
    headline = test["clean"]["at_beta"]
    acceptance = {
        "f1_macro_ge_0_80": headline["f1_macro"] >= TARGETS["f1_macro"],
        "accuracy_ge_0_90": headline["accuracy"] >= TARGETS["accuracy"],
        "int8_size_lt_70mb": export_report["size_mb"]["int8"] < TARGETS["int8_size_mb"],
        "int8_f1_drop_lt_1pt": all(d < TARGETS["int8_f1_drop"] for d in export_report["int8_f1_macro_drop"].values()),
    }
    evaluation = {
        "model": results["model"],
        "deployed_file": "toxicity_model_int8.onnx",
        "test_set": {"n": int(len(labels)), "toxic": int(labels.sum()),
                     "sources": test_df["source"].value_counts().to_dict()},
        "test_metrics": {"accuracy": headline["accuracy"], "f1_macro": headline["f1_macro"],
                         "confusion_matrix": headline["confusion_matrix"], "threshold": beta},
        "test": test,
        "asr_noise_f1_drop": test["clean"]["at_beta"]["f1_macro"] - test["asr_noisy"]["at_beta"]["f1_macro"],
        "calibration": {"method": deployed, "censor_threshold_beta": beta,
                        "fusion_toxic_threshold_theta": calibration["fusion_toxic_threshold_theta"]},
        "quantization": {"size_mb": export_report["size_mb"], "int8_f1_macro_drop": export_report["int8_f1_macro_drop"]},
        "training": {k: results[k] for k in ("config", "class_weights", "n_train", "n_val", "best_epoch",
                                             "train_seconds", "history", "n_parameters")},
        "targets": TARGETS,
        "acceptance": acceptance,
    }
    (export_dir / "toxicity_evaluation.json").write_text(json.dumps(evaluation, indent=2))
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Write toxicity_evaluation.json for the deployed model.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, default=EXPORT_DIR)
    args = parser.parse_args()
    evaluation = evaluate(args.run_dir, args.export_dir)
    print(json.dumps({"test_metrics": evaluation["test_metrics"], "acceptance": evaluation["acceptance"]}, indent=2))


if __name__ == "__main__":
    main()
