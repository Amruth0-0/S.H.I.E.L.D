"""
eval_domain_mismatch.py
=======================
ASR domain-mismatch validation: how much does toxicity detection degrade on transcript-style
text, for the Phase 1 model and the rebuilt one?

Part 1 (synthetic, corpus test split): each ASR corruption applied on its own and all together
(fillers, disfluent repeats, deletions, insertions, homophones), F1 drop vs clean text.
Part 2 (live-style set, if ``run_live_eval`` results exist): ground-truth vs faster-whisper
transcripts, F1 drop, and accuracy by WER bucket.

The improvement over Phase 1 is reported as the reduction in F1 drop (clean → ASR).

Writes ``shield_models/exported/phase2/toxicity_domain_mismatch.json``.

Usage:
    python -m shield_models.toxicity.eval_domain_mismatch --systems phase1 rebuilt --max-rows 3000
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import pandas as pd

from shield_models.preprocessing.text_preprocessing import TextPreprocessor
from shield_models.toxicity.augment_asr_noise import ASRNoiseAugmenter, NoiseConfig
from shield_models.toxicity.metrics import classification_report
from shield_models.toxicity.systems import load_system

OUTPUT_PATH = Path("shield_models/exported/phase2/toxicity_domain_mismatch.json")
DATA_DIR = Path("datasets/processed/toxicity")
LIVE_RESULTS = Path(__file__).resolve().parents[1] / "live_eval" / "results"

_OFF = NoiseConfig(filler_prob=0, repeat_prob=0, delete_prob=0, insert_prob=0, homophone_prob=0,
                   drop_apostrophe_prob=0)
NOISE_TYPES: Dict[str, NoiseConfig] = {
    "normalize_only": _OFF,
    "fillers": replace(_OFF, filler_prob=0.15),
    "repeats": replace(_OFF, repeat_prob=0.10),
    "deletions": replace(_OFF, delete_prob=0.10),
    "insertions": replace(_OFF, insert_prob=0.10),
    "homophones": replace(_OFF, homophone_prob=0.5),
    "all_default": NoiseConfig(),
}


def synthetic(system, df: pd.DataFrame, seed: int) -> Dict:
    cleaner = TextPreprocessor()
    labels = df["label"].to_numpy()
    clean_scores, _ = system.score(df["text"].tolist())
    clean = classification_report(labels, clean_scores, system.threshold)
    out = {"clean": {"f1_macro": clean["f1_macro"], "accuracy": clean["accuracy"]}}
    for name, config in NOISE_TYPES.items():
        texts = cleaner.clean_batch(ASRNoiseAugmenter(config, seed).augment_batch(df["text"].tolist()))
        scores, _ = system.score(texts)
        report = classification_report(labels, scores, system.threshold)
        out[name] = {"f1_macro": report["f1_macro"], "accuracy": report["accuracy"],
                     "f1_drop_vs_clean": clean["f1_macro"] - report["f1_macro"]}
    return out


def live(system_name: str, asr: str) -> Dict:
    path = LIVE_RESULTS / f"{system_name}_{asr}_metrics.json"
    if not path.exists():
        return {"status": "not run yet (needs the frozen live-style set)"}
    m = json.loads(path.read_text())
    return {"f1_macro_ground_truth": m["ground_truth_transcripts"]["f1_macro"],
            "f1_macro_asr": m["asr_transcripts"]["f1_macro"], "f1_drop": m["asr_f1_drop"],
            "mean_wer": m["mean_wer"], "accuracy_by_wer_bucket": m["by"]["wer_bucket"]}


def run(systems: List[str], data_dir: Path, max_rows: int, asr: str, seed: int = 29) -> Dict:
    test = pd.read_csv(data_dir / "test.csv", keep_default_na=False)
    test = test.sample(n=min(max_rows, len(test)), random_state=seed)
    report: Dict = {"n_synthetic": int(len(test)), "asr_model": asr, "systems": {}}
    for name in systems:
        system = load_system(name)
        report["systems"][name] = {"mode": system.mode, "threshold": system.threshold,
                                   "synthetic": synthetic(system, test, seed), "live": live(name, asr)}
    if {"phase1", "rebuilt"} <= set(report["systems"]):
        p1, rb = report["systems"]["phase1"], report["systems"]["rebuilt"]
        report["improvement_over_phase1"] = {
            "synthetic_all_noise_f1_drop_reduction": p1["synthetic"]["all_default"]["f1_drop_vs_clean"]
            - rb["synthetic"]["all_default"]["f1_drop_vs_clean"],
            "synthetic_all_noise_f1_gain": rb["synthetic"]["all_default"]["f1_macro"] - p1["synthetic"]["all_default"]["f1_macro"],
        }
        if "f1_drop" in p1["live"] and "f1_drop" in rb["live"]:
            report["improvement_over_phase1"].update({
                "live_f1_drop_reduction": p1["live"]["f1_drop"] - rb["live"]["f1_drop"],
                "live_asr_f1_gain": rb["live"]["f1_macro_asr"] - p1["live"]["f1_macro_asr"],
            })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR domain-mismatch validation for toxicity models.")
    parser.add_argument("--systems", nargs="+", default=["phase1", "rebuilt"])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--asr", default="tiny")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    report = run(args.systems, args.data_dir, args.max_rows, args.asr)
    args.output.write_text(json.dumps(report, indent=2))
    for name, r in report["systems"].items():
        s = r["synthetic"]
        print(f"{name} ({r['mode']}): clean F1 {s['clean']['f1_macro']:.3f}, all-noise F1 "
              f"{s['all_default']['f1_macro']:.3f} (drop {s['all_default']['f1_drop_vs_clean']:.3f})")
    if "improvement_over_phase1" in report:
        print(json.dumps(report["improvement_over_phase1"], indent=2))


if __name__ == "__main__":
    main()
