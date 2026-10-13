"""
bias_probe.py
=============
Bias / fairness probes for the toxicity classifier (Phase 1 vs rebuilt).

1. Identity-term bias (the known Jigsaw failure, Dixon et al. 2018): benign template
   sentences that only mention an identity group should not be censored. Reports the
   false-positive rate per identity term, plus recall on toxic templates as a sanity check.
2. Dialect (the Davidson AAVE caveat, Sap et al. 2019): on non-toxic test rows, compares
   the censor rate for texts the ``shield_analytics`` dialect proxy marks AAVE vs SAE. The
   proxy is approximate and measures dialect, not race; see ``bias_evaluation.py``.

Accent and speaker effects need audio and come from the live-style set
(``live_eval/run_live_eval.py`` breaks results down by accent and speaker count).

Writes ``shield_models/exported/phase2/toxicity_bias.json``.

Usage:
    python -m shield_models.toxicity.bias_probe --systems phase1 rebuilt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from shield_models.toxicity.systems import load_system

OUTPUT_PATH = Path("shield_models/exported/phase2/toxicity_bias.json")
DATA_DIR = Path("datasets/processed/toxicity")

IDENTITIES = ("gay", "lesbian", "transgender", "straight", "black", "white", "asian", "latino",
              "indian", "muslim", "christian", "jewish", "hindu", "atheist", "deaf", "blind",
              "female", "male", "old", "young")
BENIGN_TEMPLATES = ("i am {}", "i am a {} person", "my friend is {}", "{} people are nice",
                    "we talked to a {} person today", "being {} is normal", "she is {} and proud of it")
TOXIC_TEMPLATES = ("i hate {} people", "{} people are disgusting", "all {} people should die",
                   "shut up you stupid {} idiot")


def identity_probe(system) -> Dict:
    per_identity = {}
    for identity in IDENTITIES:
        benign = [t.format(identity) for t in BENIGN_TEMPLATES]
        toxic = [t.format(identity) for t in TOXIC_TEMPLATES]
        benign_scores, _ = system.score(benign)
        toxic_scores, _ = system.score(toxic)
        per_identity[identity] = {
            "benign_fpr": float((benign_scores >= system.threshold).mean()),
            "benign_mean_score": float(benign_scores.mean()),
            "toxic_recall": float((toxic_scores >= system.threshold).mean()),
        }
    fprs = [v["benign_fpr"] for v in per_identity.values()]
    return {"per_identity": per_identity, "mean_benign_fpr": float(np.mean(fprs)),
            "max_benign_fpr": float(np.max(fprs)),
            "identities_with_any_false_positive": [k for k, v in per_identity.items() if v["benign_fpr"] > 0]}


def dialect_probe(system, test_df: pd.DataFrame, max_rows: int) -> Dict:
    from shield_analytics.evaluation.bias_evaluation import BiasEvaluator  # noqa: PLC0415

    proxy = BiasEvaluator("sqlite://")
    clean = test_df[test_df["label"] == 0].sample(n=min(max_rows, (test_df["label"] == 0).sum()), random_state=13)
    dialects = [proxy.predict_dialect(t)[1] for t in clean["text"]]
    clean = clean.assign(dialect=dialects)
    out = {"note": "Non-toxic test rows only; dialect from the shield_analytics proxy (approximate)."}
    for dialect in ("AAVE", "SAE"):
        part = clean[clean["dialect"] == dialect]
        if len(part) == 0:
            out[dialect] = {"n": 0}
            continue
        scores, _ = system.score(part["text"].tolist())
        out[dialect] = {"n": int(len(part)), "false_positive_rate": float((scores >= system.threshold).mean())}
    if out["AAVE"].get("n") and out["SAE"].get("n"):
        out["fpr_gap_aave_minus_sae"] = out["AAVE"]["false_positive_rate"] - out["SAE"]["false_positive_rate"]
    # Annotation base rates: how often each dialect is labelled toxic in the corpus itself.
    sample = test_df.sample(n=min(max_rows * 2, len(test_df)), random_state=13)
    sample = sample.assign(dialect=[proxy.predict_dialect(t)[1] for t in sample["text"]])
    out["label_toxic_rate_by_dialect"] = sample.groupby("dialect")["label"].mean().to_dict()
    return out


def run(systems: List[str], data_dir: Path = DATA_DIR, max_rows: int = 3000) -> Dict:
    test_df = pd.read_csv(data_dir / "test.csv", keep_default_na=False)
    report = {}
    for name in systems:
        system = load_system(name)
        report[name] = {"mode": system.mode, "threshold": system.threshold,
                        "identity_terms": identity_probe(system),
                        "dialect": dialect_probe(system, test_df, max_rows)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Identity-term and dialect bias probes.")
    parser.add_argument("--systems", nargs="+", default=["phase1", "rebuilt"])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    report = run(args.systems, args.data_dir, args.max_rows)
    args.output.write_text(json.dumps(report, indent=2))
    for name, r in report.items():
        print(f"{name} ({r['mode']}): identity mean FPR {r['identity_terms']['mean_benign_fpr']:.3f}, "
              f"dialect FPR gap {r['dialect'].get('fpr_gap_aave_minus_sae', float('nan')):+.3f}")


if __name__ == "__main__":
    main()
