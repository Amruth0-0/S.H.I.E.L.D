"""
evaluate_toxicity.py
====================
Held-out accuracy of exported toxicity models, through the production
``ToxicityInference`` ONNX wrapper (same tokenisation, padding and
temperature as the live pipeline).

Test sets:

- ``mutox_devtest``: MuTox English ``devtest`` (the frozen test partition),
  ground-truth transcript text, and the same text ASR-normalised (lowercase,
  no punctuation) as a proxy for Whisper output.
- ``mutox_live_clips``: the devtest clips in the live evaluation set
  (``--live-sources``, the ``sources.csv`` written by
  ``backend/evaluation/public_test_set.py``).
- ``jigsaw_test``: the Jigsaw manifest ``test`` split (scripted text).

A text counts as toxic when P(toxic) >= 0.5, the pipeline's ``offensive``
band (``PIPELINE_OFFENSIVE_THRESHOLD``) — what ``live_eval`` scores as toxic.
Metrics at the ``toxic`` band (0.7) are reported too, plus the
threshold-free ROC-AUC and average precision (AP), which do not depend on the
test set's toxic share (MuTox devtest is ~17 % toxic, the live clips ~47 %).

Usage:
    python -m shield_models.benchmarks.evaluate_toxicity --variant spoken jigsaw \\
        --mutox datasets/raw/sources/mutox/mutox.tsv \\
        --jigsaw-manifest datasets/metadata/jigsaw_manifest.json \\
        --live-sources datasets/raw/live_eval/sources.csv --out toxicity_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from shield_models.inference.toxicity_inference import MODEL_VARIANTS, ToxicityInference
from shield_models.training.train_toxicity import (
    DEFAULT_JIGSAW_MANIFEST,
    DEFAULT_MUTOX_TSV,
    FROZEN_TEST_PARTITION,
    TextSample,
    asr_normalise,
    binary_metrics,
    load_jigsaw,
    load_mutox,
)

logger = logging.getLogger(__name__)

BANDS = {"offensive@0.5": 0.5, "toxic@0.7": 0.7}


def live_clip_ids(sources_csv: Path) -> List[str]:
    """MuTox ids of the live evaluation clips (``corpus == MuTox`` rows of ``sources.csv``)."""
    with open(sources_csv, encoding="utf-8", newline="") as fh:
        return [row["original"] for row in csv.DictReader(fh) if row["corpus"] == "MuTox"]


def score(engine: ToxicityInference, texts: Sequence[str]) -> np.ndarray:
    return np.array([engine.predict(t)["toxicity_score"] for t in texts], dtype=float)


def roc_auc(y_true: Sequence[int], score_: np.ndarray) -> float:
    """Probability that a random toxic sample outscores a random clean one (ties count half)."""
    y = np.asarray(y_true, dtype=int)
    pos, neg = score_[y == 1], score_[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def average_precision(y_true: Sequence[int], score_: np.ndarray) -> float:
    """Mean precision at the rank of each toxic sample (sorted by descending score)."""
    y = np.asarray(y_true, dtype=int)[np.argsort(-score_, kind="stable")]
    if not y.sum():
        return float("nan")
    precision_at_k = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float(precision_at_k[y == 1].mean())


def report(y_true: Sequence[int], p_toxic: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {band: binary_metrics(y_true, p_toxic >= t) for band, t in BANDS.items()}
    out["roc_auc"] = roc_auc(y_true, p_toxic)
    out["average_precision"] = average_precision(y_true, p_toxic)
    return out


def evaluate_engine(engine: ToxicityInference, test_sets: Dict[str, List[TextSample]]) -> Dict[str, Any]:
    """Metrics per test set; MuTox sets also scored on ASR-normalised text."""
    results: Dict[str, Any] = {}
    for name, samples in test_sets.items():
        y = [s.label for s in samples]
        results[name] = report(y, score(engine, [s.text for s in samples]))
        if name.startswith("mutox"):
            results[f"{name}_asr_normalised"] = report(y, score(engine, [asr_normalise(s.text) for s in samples]))
        logger.info("%s %s: F1 %.4f", engine.model_path.name, name, results[name]["offensive@0.5"]["f1"])
    return results


def build_test_sets(
    mutox: Path, jigsaw_manifest: Path, live_sources: Optional[Path], jigsaw_limit: Optional[int]
) -> Dict[str, List[TextSample]]:
    sets = {"mutox_devtest": load_mutox(mutox, [FROZEN_TEST_PARTITION], allow_test=True)}
    if live_sources is not None:
        sets["mutox_live_clips"] = load_mutox(
            mutox, [FROZEN_TEST_PARTITION], allow_test=True, ids=live_clip_ids(live_sources)
        )
    sets["jigsaw_test"] = load_jigsaw(jigsaw_manifest, "test", jigsaw_limit)
    return sets


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out accuracy of exported toxicity models")
    parser.add_argument("--variant", nargs="+", default=list(MODEL_VARIANTS), choices=list(MODEL_VARIANTS))
    parser.add_argument("--model", type=Path, nargs="*", default=[], help="Extra ONNX files to evaluate.")
    parser.add_argument("--mutox", type=Path, default=DEFAULT_MUTOX_TSV)
    parser.add_argument("--jigsaw-manifest", type=Path, default=DEFAULT_JIGSAW_MANIFEST)
    parser.add_argument("--live-sources", type=Path, help="live_eval sources.csv (adds mutox_live_clips).")
    parser.add_argument("--jigsaw-limit", type=int, help="Random sample of the Jigsaw test split.")
    parser.add_argument("--out", type=Path, help="Write the results JSON here.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")

    test_sets = build_test_sets(args.mutox, args.jigsaw_manifest, args.live_sources, args.jigsaw_limit)
    engines = [ToxicityInference(variant=v) for v in args.variant]
    engines += [ToxicityInference(model_path=m) for m in args.model]
    results = {
        "sizes": {name: {"n": len(s), "toxic": sum(x.label for x in s)} for name, s in test_sets.items()},
        "models": {e.model_path.name: evaluate_engine(e, test_sets) for e in engines},
    }
    text = json.dumps(results, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
