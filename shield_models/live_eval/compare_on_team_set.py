"""
compare_on_team_set.py
======================
Score the toxicity systems on the team's public live test set (584 clips: CREMA-D + MuTox
English devtest, built on ``main`` by ``backend/evaluation/public_test_set.py``), next to the
model ``main`` ships.

``main``'s ``backend/evaluation/live_eval.py`` writes ``per_clip.csv`` with, per clip, the
annotated transcript, the whole-clip Whisper transcript and its own toxicity predictions on
both. This script re-scores exactly those two transcripts with ``rebuilt`` (and ``phase1``),
so every system sees the same audio, the same ASR output and the same labels. Nothing here
selects, drops or edits clips: every row of ``per_clip.csv`` is scored. An empty ASR
transcript counts as non-toxic, as in ``live_eval.py``.

Outputs in ``--out``:
  per_clip_compare.csv   per clip: labels, transcripts, P(toxic) and decision per system
  compare.json           metrics per system x text source x corpus, paired tests vs main
  compare.md             the same as tables

Usage (from the toxicity worktree, after running main's live_eval on the team set):
    python -m shield_models.live_eval.compare_on_team_set \\
        --per-clip ../SHIELD/datasets/raw/live_eval/results/per_clip.csv \\
        --out shield_models/live_eval/results/team_set
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from shield_models.toxicity.metrics import classification_report
from shield_models.toxicity.systems import SYSTEMS, load_system

MAIN = "main"
SOURCES = {"gt": ("transcript_gt", "toxic_pred_gt_text", "p_toxic_gt_text"),
           "asr": ("transcript_asr", "toxic_pred_asr_text", "p_toxic_asr_text")}
REQUIRED = ["file", "category", "toxic_true"] + [c for cols in SOURCES.values() for c in cols]
BOOTSTRAP = 2000
SEED = 2026


def corpus_of(category: str) -> str:
    return "mutox" if category.startswith("natural_") else "cremad"


def load_per_clip(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}; is it main's live_eval per_clip.csv?")
    df["toxic_true"] = df["toxic_true"].astype(int)
    df["corpus"] = df["category"].map(corpus_of)
    return df


def mcnemar_exact(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict:
    """Two-sided exact McNemar test on the clips where exactly one of the two systems is right."""
    a_only = int(((pred_a == y) & (pred_b != y)).sum())
    b_only = int(((pred_b == y) & (pred_a != y)).sum())
    n, k = a_only + b_only, min(a_only, b_only)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"a_right_b_wrong": a_only, "b_right_a_wrong": b_only, "p_value": p}


def f1_diff_ci(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict:
    """Paired bootstrap 95% CI of toxic-class F1(a) - F1(b), resampling clips."""
    def f1(yy: np.ndarray, pp: np.ndarray) -> float:
        tp = ((pp == 1) & (yy == 1)).sum()
        denom = 2 * tp + ((pp == 1) & (yy == 0)).sum() + ((pp == 0) & (yy == 1)).sum()
        return 2 * tp / denom if denom else 0.0

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(BOOTSTRAP, len(y)))
    diffs = np.array([f1(y[i], pred_a[i]) - f1(y[i], pred_b[i]) for i in idx])
    return {"f1_diff": f1(y, pred_a) - f1(y, pred_b),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def score_systems(df: pd.DataFrame, systems: Sequence[str]) -> Dict[str, Dict]:
    """Add p_<system>_<source> and pred_<system>_<source> columns; return each system's info."""
    info = {MAIN: {"threshold": "main's own decision", "mode": "main live_eval predictions"}}
    for source, (text_col, pred_col, p_col) in SOURCES.items():
        df[f"p_{MAIN}_{source}"] = df[p_col].astype(float)
        df[f"pred_{MAIN}_{source}"] = df[pred_col].astype(int)
    for name in systems:
        system = load_system(name)
        info[name] = {"threshold": system.threshold, "mode": system.mode}
        for source, (text_col, _, _) in SOURCES.items():
            texts = df[text_col].tolist()
            nonempty = [i for i, t in enumerate(texts) if t.strip()]
            probs = np.zeros(len(texts))
            if nonempty:
                probs[nonempty], _ = system.score([texts[i] for i in nonempty])
            df[f"p_{name}_{source}"] = probs.round(4)
            df[f"pred_{name}_{source}"] = (probs >= system.threshold).astype(int)
    return info


def summarise(df: pd.DataFrame, names: Sequence[str]) -> Dict:
    groups = {"all": df, "mutox": df[df["corpus"] == "mutox"], "cremad": df[df["corpus"] == "cremad"]}
    metrics: Dict = {}
    for name in names:
        for source in SOURCES:
            for group, rows in groups.items():
                if len(rows):
                    metrics.setdefault(name, {}).setdefault(source, {})[group] = classification_report(
                        rows["toxic_true"], rows[f"pred_{name}_{source}"], threshold=0.5)
    y = df["toxic_true"].to_numpy()
    paired = {name: {source: {**mcnemar_exact(y, df[f"pred_{name}_{source}"].to_numpy(),
                                              df[f"pred_{MAIN}_{source}"].to_numpy()),
                              **f1_diff_ci(y, df[f"pred_{name}_{source}"].to_numpy(),
                                           df[f"pred_{MAIN}_{source}"].to_numpy())}
                     for source in SOURCES}
              for name in names if name != MAIN}
    by_category = {
        cat: {name: {source: int((rows[f"pred_{name}_{source}"] == rows["toxic_true"]).sum())
                     for source in SOURCES} for name in names} | {"n": int(len(rows))}
        for cat, rows in df.groupby("category")
    }
    return {"n_clips": int(len(df)), "n_toxic": int(y.sum()), "metrics": metrics,
            "paired_vs_main": paired, "correct_by_category": by_category}


def format_markdown(report: Dict) -> str:
    names = list(report["systems"])
    lines = [
        "# Toxicity systems on the team's public live test set",
        "",
        f"{report['n_clips']} clips ({report['n_toxic']} toxic), every clip of `per_clip.csv` scored. "
        "Public-corpus audio (CREMA-D, MuTox English devtest), not team recordings. "
        "`gt` = annotated transcript, `asr` = whole-clip Whisper transcript from main's run.",
        "",
        "| System | Text | Corpus | Toxic F1 | Precision | Recall | FPR | Accuracy | Macro F1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for source, groups in report["metrics"][name].items():
            for group, m in groups.items():
                lines.append(f"| {name} | {source} | {group} | {m['f1_toxic']:.3f} | {m['precision_toxic']:.3f} | "
                             f"{m['recall_toxic']:.3f} | {m['false_positive_rate']:.3f} | {m['accuracy']:.3f} | "
                             f"{m['f1_macro']:.3f} |")
    lines += ["", "## Paired comparison with main (all clips)", "",
              "| System | Text | Toxic F1 − main | 95% CI | Right where main wrong | Wrong where main right | "
              "McNemar p |", "|---|---|---|---|---|---|---|"]
    for name, sources in report["paired_vs_main"].items():
        for source, p in sources.items():
            lines.append(f"| {name} | {source} | {p['f1_diff']:+.3f} | [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | "
                         f"{p['a_right_b_wrong']} | {p['b_right_a_wrong']} | {p['p_value']:.3g} |")
    lines += ["", "## Correct clips per category", "",
              "| Category | n | " + " | ".join(f"{n} gt | {n} asr" for n in names) + " |",
              "|---|---|" + "---|" * (2 * len(names))]
    for cat, row in report["correct_by_category"].items():
        lines.append(f"| {cat} | {row['n']} | " + " | ".join(f"{row[n]['gt']} | {row[n]['asr']}" for n in names) + " |")
    lines += ["", "Systems: " + "; ".join(f"`{n}` threshold {i['threshold']} ({i['mode']})"
                                         for n, i in report["systems"].items()), ""]
    return "\n".join(lines)


def run(per_clip: Path, out_dir: Path, systems: Sequence[str]) -> Dict:
    df = load_per_clip(per_clip)
    info = score_systems(df, systems)
    report = {"source": str(per_clip), "systems": info, **summarise(df, list(info))}
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ["file", "category", "corpus", "toxic_true", "transcript_gt", "transcript_asr"]
    scored = [f"{kind}_{name}_{source}" for name in info for source in SOURCES for kind in ("p", "pred")]
    df[keep + scored].to_csv(out_dir / "per_clip_compare.csv", index=False)
    (out_dir / "compare.json").write_text(json.dumps(report, indent=2))
    (out_dir / "compare.md").write_text(format_markdown(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare toxicity systems on the team's public live test set.")
    parser.add_argument("--per-clip", type=Path, required=True, help="main's live_eval results/per_clip.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "team_set")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=SYSTEMS)
    args = parser.parse_args()
    report = run(args.per_clip, args.out, args.systems)
    print((args.out / "compare.md").read_text())
    print(f"Wrote {args.out} ({report['n_clips']} clips)")


if __name__ == "__main__":
    main()
