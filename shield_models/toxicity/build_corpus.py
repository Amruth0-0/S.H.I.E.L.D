"""
build_corpus.py
===============
Merge the toxicity sources into one deduplicated, split corpus.

Steps:
  1. Load every requested source (``data_sources.load_sources``).
  2. Clean text with the Issue #1 ``TextPreprocessor`` (lowercase, no URLs/mentions/punctuation).
  3. Deduplicate on the cleaned text across all sources. When the same text appears in
     Jigsaw and in Davidson/OLID/HateSpeech, the non-Jigsaw copy is kept; texts whose
     copies carry conflicting labels are dropped.
  4. Keep official splits (Jigsaw manifest, OLID); split the rest 80/10/10, stratified
     by label, with a fixed seed.
  5. Write ``train.csv``, ``val.csv``, ``test.csv`` and ``corpus_stats.json``.

Usage:
    python -m shield_models.toxicity.build_corpus --sources jigsaw davidson olid hatespeech
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from shield_models.preprocessing.text_preprocessing import TextPreprocessor
from shield_models.toxicity.data_sources import load_sources

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT = Path("datasets/processed/toxicity")
SPLIT_FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
# Lower rank wins when the same text appears in several sources.
SOURCE_PRIORITY = {"davidson": 0, "olid": 1, "hatespeech": 2, "jigsaw": 3}


def clean_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize text and drop rows that are empty after cleaning."""
    preprocessor = TextPreprocessor()
    df = df.copy()
    df["text"] = preprocessor.clean_batch(df["text"].astype(str).tolist())
    return df[df["text"].map(preprocessor.is_valid)].reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate texts across sources, preferring non-Jigsaw copies."""
    conflicting = df.groupby("text")["label"].nunique()
    conflicting = set(conflicting[conflicting > 1].index)
    df = df[~df["text"].isin(conflicting)]
    df = df.assign(_rank=df["source"].map(SOURCE_PRIORITY).fillna(99))
    df = df.sort_values("_rank", kind="stable").drop_duplicates("text", keep="first")
    logger.info("Dropped %d texts with conflicting labels across copies", len(conflicting))
    return df.drop(columns="_rank").reset_index(drop=True)


def assign_splits(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Fill ``unassigned`` splits with a stratified 80/10/10 split per source."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    for (source, label), idx in df[df["split"] == "unassigned"].groupby(["source", "label"]).groups.items():
        shuffled = rng.permutation(np.asarray(idx))
        n_train = int(len(shuffled) * SPLIT_FRACTIONS["train"])
        n_val = int(len(shuffled) * SPLIT_FRACTIONS["val"])
        df.loc[shuffled[:n_train], "split"] = "train"
        df.loc[shuffled[n_train:n_train + n_val], "split"] = "val"
        df.loc[shuffled[n_train + n_val:], "split"] = "test"
    return df


def corpus_stats(df: pd.DataFrame) -> dict:
    stats = {}
    for (source, split), part in df.groupby(["source", "split"]):
        stats.setdefault(source, {})[split] = {"n": int(len(part)), "toxic": int(part["label"].sum())}
    return stats


def build_corpus(sources: List[str], output_dir: Path = DEFAULT_OUTPUT, seed: int = 13) -> dict:
    raw = load_sources(sources)
    df = assign_splits(deduplicate(clean_texts(raw)), seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_FRACTIONS:
        df[df["split"] == split].to_csv(output_dir / f"{split}.csv", index=False)
    stats = {"sources": sources, "rows_before_dedup": int(len(raw)), "rows": int(len(df)),
             "per_source": corpus_stats(df), "seed": seed}
    (output_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2))
    logger.info("Wrote %d rows to %s", len(df), output_dir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the merged toxicity corpus.")
    parser.add_argument("--sources", nargs="+", default=["jigsaw", "davidson", "olid", "hatespeech"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    print(json.dumps(build_corpus(args.sources, args.output_dir, args.seed), indent=2))


if __name__ == "__main__":
    main()
