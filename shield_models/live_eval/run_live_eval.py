"""
run_live_eval.py
================
Score a toxicity system on the frozen live-style set, on ground-truth AND ASR transcripts.

Scoring both lets the report separate classifier error (wrong on the ground truth) from ASR
error propagation (right on the ground truth, wrong on the ASR transcript).

Outputs in ``live_eval/results/``:
  <system>_<asr>_predictions.csv   per clip: scores, decisions, latency, WER, metadata
  <system>_<asr>_metrics.json      accuracy / F1 / confusion matrix / calibration on gt and asr,
                                   latency p50/p95, breakdowns by condition, accent, speakers, WER

Usage:
    python -m shield_models.live_eval.run_live_eval --system phase1 --asr tiny
    python -m shield_models.live_eval.run_live_eval --system rebuilt --asr tiny
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from shield_models.live_eval.freeze_live_set import LIVE_DIR, load_live_set
from shield_models.toxicity.metrics import classification_report, expected_calibration_error, reliability_curve
from shield_models.toxicity.systems import SYSTEMS, load_system

RESULTS_DIR = LIVE_DIR / "results"
BREAKDOWNS = ("noise_condition", "accents", "n_speakers", "speech_style", "mic")


def wer_bucket(wer: float) -> str:
    if wer == 0.0:
        return "0"
    if wer <= 0.2:
        return "(0, 0.2]"
    return "(0.2, 0.4]" if wer <= 0.4 else "> 0.4"


def summarize(df: pd.DataFrame, score_col: str, threshold: float) -> Dict:
    labels, scores = df["toxic_label"].to_numpy(), df[score_col].to_numpy()
    return {**classification_report(labels, scores, threshold),
            "ece": expected_calibration_error(labels, scores), "reliability": reliability_curve(labels, scores, 5)}


def grouped(df: pd.DataFrame, column: str, score_col: str, threshold: float) -> Dict:
    out = {}
    for value, part in df.groupby(column):
        report = classification_report(part["toxic_label"], part[score_col], threshold)
        out[str(value)] = {k: report[k] for k in ("n", "accuracy", "f1_macro", "recall_toxic", "false_positive_rate")}
    return out


def evaluate(system_name: str, asr_model: str) -> Dict:
    clips = load_live_set()
    asr = pd.read_csv(LIVE_DIR / "annotations" / f"asr_{asr_model}.csv", keep_default_na=False)
    df = clips.merge(asr, on="clip_id", how="left", validate="one_to_one")
    system = load_system(system_name)
    df["score_gt"], df["latency_gt_ms"] = system.score(df["transcript_gt"].tolist())
    df["score_asr"], df["latency_asr_ms"] = system.score(df["asr_transcript"].tolist())
    df["censor_gt"] = df["score_gt"] >= system.threshold
    df["censor_asr"] = df["score_asr"] >= system.threshold
    df["wer_bucket"] = df["wer"].map(wer_bucket)

    latencies = np.concatenate([df["latency_gt_ms"], df["latency_asr_ms"]])
    metrics = {
        "system": system_name, "mode": system.mode, "threshold": system.threshold, "asr_model": asr_model,
        "n_clips": int(len(df)), "n_toxic": int(df["toxic_label"].sum()),
        "ground_truth_transcripts": summarize(df, "score_gt", system.threshold),
        "asr_transcripts": summarize(df, "score_asr", system.threshold),
        "mean_wer": float(df["wer"].mean()),
        "toxicity_latency_ms": {"p50": float(np.percentile(latencies, 50)), "p95": float(np.percentile(latencies, 95)),
                                "max": float(latencies.max())},
        "asr_latency_ms": {"p50": float(df["asr_latency_ms"].quantile(0.5)), "p95": float(df["asr_latency_ms"].quantile(0.95))},
        "by": {col: grouped(df, col, "score_asr", system.threshold) for col in BREAKDOWNS + ("wer_bucket",)},
    }
    metrics["asr_f1_drop"] = (metrics["ground_truth_transcripts"]["f1_macro"]
                              - metrics["asr_transcripts"]["f1_macro"])
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = RESULTS_DIR / f"{system_name}_{asr_model}"
    df.drop(columns=["audio_path"]).to_csv(f"{stem}_predictions.csv", index=False)
    Path(f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a toxicity system on the live-style set.")
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--asr", default="tiny", help="Which asr_<model>.csv to use.")
    args = parser.parse_args()
    m = evaluate(args.system, args.asr)
    for name in ("ground_truth_transcripts", "asr_transcripts"):
        r = m[name]
        print(f"{name}: accuracy {r['accuracy']:.3f}, macro F1 {r['f1_macro']:.3f}, ECE {r['ece']:.3f}")
    print(f"toxicity latency p50 {m['toxicity_latency_ms']['p50']:.1f} ms, p95 {m['toxicity_latency_ms']['p95']:.1f} ms")


if __name__ == "__main__":
    main()
