"""
data_sources.py
===============
Download, load and binarize the toxicity training corpora to the Issue #1 schema.

Every loader returns a DataFrame with columns ``text, label, source, split`` where
``label`` is 0 (non_toxic) or 1 (toxic) and ``split`` is train / val / test, or
``unassigned`` when the source ships no official split.

| Source     | Native labels                              | Binary mapping                  | License                                  |
|------------|--------------------------------------------|---------------------------------|------------------------------------------|
| Jigsaw     | 6 binary columns, or continuous ``target`` | any column = 1, or target ≥ 0.5 | CC0 (labels); comment text CC BY-SA 3.0  |
| Davidson   | 0 hate, 1 offensive, 2 neither             | 0, 1 → 1; 2 → 0                 | MIT (repository license)                 |
| OLID       | OFF / NOT (subtask A)                      | OFF → 1; NOT → 0                | Research use (SemEval-2019 Task 6 terms) |
| HateSpeech | hate / noHate / relation / idk/skip        | hate → 1; noHate → 0; rest drop | CC BY-SA 3.0                             |
| Waseem     | racism / sexism / none (tweet IDs only)    | not loaded                      | Text not redistributable (Twitter ToS)   |

Waseem & Hovy (2016) is published as tweet IDs only. Hydrating them requires the
Twitter/X API, and redistributed text mirrors have unclear terms, so it is excluded.
See ``datasets/README.md`` for the full licensing notes.

Usage:
    python -m shield_models.toxicity.data_sources --download davidson olid hatespeech
"""

from __future__ import annotations

import argparse
import io
import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, List

import pandas as pd

from shield_models.preprocessing.text_preprocessing import JIGSAW_TOXIC_COLUMNS

logger = logging.getLogger(__name__)

RAW_ROOT = Path("datasets/raw")
JIGSAW_MANIFEST = Path("datasets/metadata/jigsaw_manifest.json")
JIGSAW_CONTINUOUS_THRESHOLD = 0.5

DAVIDSON_URL = (
    "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/"
    "master/data/labeled_data.csv"
)
HATESPEECH_ZIP_URL = "https://github.com/Vicomtech/hate-speech-dataset/archive/refs/heads/master.zip"
OLID_HF_DATASET = ("cardiffnlp/tweet_eval", "offensive")

COLUMNS = ["text", "label", "source", "split"]


def _frame(texts, labels, source: str, splits) -> pd.DataFrame:
    df = pd.DataFrame({"text": texts, "label": labels, "source": source, "split": splits})
    df["label"] = df["label"].astype(int)
    return df[COLUMNS]


# ─── Jigsaw ───────────────────────────────────────────────────────────────────


def binarize_jigsaw(df: pd.DataFrame) -> pd.Series:
    """Binarize Jigsaw labels.

    Toxic Comment Classification (2018) ships six 0/1 columns: toxic if any is 1.
    Unintended Bias / Civil Comments ships a continuous ``target`` (or ``toxicity``)
    fraction of annotators: toxic if ≥ 0.5, the threshold Jigsaw itself uses.
    """
    for continuous in ("target", "toxicity"):
        if continuous in df.columns:
            return (df[continuous].astype(float) >= JIGSAW_CONTINUOUS_THRESHOLD).astype(int)
    present = [c for c in JIGSAW_TOXIC_COLUMNS if c in df.columns]
    if not present:
        raise ValueError("Jigsaw frame has neither a continuous target nor the 6 label columns.")
    return (df[present].astype(float).max(axis=1) >= 1).astype(int)


def load_jigsaw(path: Path = JIGSAW_MANIFEST) -> pd.DataFrame:
    """Load Jigsaw from the Issue #1 manifest (already binarized, with splits) or a raw CSV."""
    path = Path(path)
    if path.suffix == ".json":
        df = pd.read_json(path)
        return _frame(df["text"], df["shield_label"], "jigsaw", df["split"])
    df = pd.read_csv(path)
    text_col = "comment_text" if "comment_text" in df.columns else "text"
    return _frame(df[text_col], binarize_jigsaw(df), "jigsaw", "unassigned")


# ─── Davidson ─────────────────────────────────────────────────────────────────


def download_davidson(root: Path = RAW_ROOT) -> Path:
    target = root / "davidson" / "labeled_data.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DAVIDSON_URL, target)
    return target


def load_davidson(path: Path = RAW_ROOT / "davidson" / "labeled_data.csv") -> pd.DataFrame:
    """Davidson et al. (2017): class 0 hate and 1 offensive are toxic, 2 neither is not."""
    df = pd.read_csv(path)
    return _frame(df["tweet"], (df["class"] != 2).astype(int), "davidson", "unassigned")


# ─── OLID ─────────────────────────────────────────────────────────────────────


def download_olid(root: Path = RAW_ROOT) -> Path:
    """Fetch OLID subtask A via the TweetEval mirror and store it as CSV."""
    from datasets import load_dataset  # noqa: PLC0415  (only needed for download)

    target = root / "olid" / "olid_subtask_a.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    name, config = OLID_HF_DATASET
    parts = []
    for hf_split, split in (("train", "train"), ("validation", "val"), ("test", "test")):
        part = load_dataset(name, config, split=hf_split).to_pandas()
        part["split"] = split
        parts.append(part)
    pd.concat(parts).to_csv(target, index=False)
    return target


def load_olid(path: Path = RAW_ROOT / "olid" / "olid_subtask_a.csv") -> pd.DataFrame:
    """OLID subtask A: 1 = offensive (OFF), 0 = not offensive (NOT)."""
    df = pd.read_csv(path)
    if "subtask_a" in df.columns:  # original OLID TSV converted to CSV
        labels = (df["subtask_a"] == "OFF").astype(int)
        return _frame(df["tweet"], labels, "olid", df.get("split", "unassigned"))
    return _frame(df["text"], df["label"], "olid", df["split"])


# ─── HateSpeech (de Gibert et al., 2018) ──────────────────────────────────────


def download_hatespeech(root: Path = RAW_ROOT) -> Path:
    """Fetch the Stormfront hate speech dataset and flatten it to one CSV."""
    target = root / "hatespeech" / "hatespeech.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(HATESPEECH_ZIP_URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    names = archive.namelist()
    meta_name = next(n for n in names if n.endswith("annotations_metadata.csv"))
    meta = pd.read_csv(archive.open(meta_name))
    by_file = {Path(n).stem: n for n in names if "/all_files/" in n and n.endswith(".txt")}
    meta["text"] = [
        archive.read(by_file[fid]).decode("utf-8", errors="replace").strip()
        if fid in by_file else None
        for fid in meta["file_id"]
    ]
    meta.dropna(subset=["text"]).to_csv(target, index=False)
    return target


def load_hatespeech(path: Path = RAW_ROOT / "hatespeech" / "hatespeech.csv") -> pd.DataFrame:
    """Keep only sentences annotated hate / noHate; 'relation' and 'idk/skip' are ambiguous."""
    df = pd.read_csv(path)
    df = df[df["label"].isin(["hate", "noHate"])]
    return _frame(df["text"], (df["label"] == "hate").astype(int), "hatespeech", "unassigned")


# ─── Registry ─────────────────────────────────────────────────────────────────

LOADERS: Dict[str, Callable[..., pd.DataFrame]] = {
    "jigsaw": load_jigsaw,
    "davidson": load_davidson,
    "olid": load_olid,
    "hatespeech": load_hatespeech,
}
DOWNLOADERS: Dict[str, Callable[..., Path]] = {
    "davidson": download_davidson,
    "olid": download_olid,
    "hatespeech": download_hatespeech,
}
EXCLUDED_SOURCES: Dict[str, str] = {
    "waseem": "Published as tweet IDs only; text cannot be hydrated or redistributed.",
}


def load_sources(names: List[str]) -> pd.DataFrame:
    """Load and concatenate the named sources."""
    frames = []
    for name in names:
        if name in EXCLUDED_SOURCES:
            logger.warning("Skipping %s: %s", name, EXCLUDED_SOURCES[name])
            continue
        frame = LOADERS[name]()
        logger.info("Loaded %s: %d rows, %.1f%% toxic", name, len(frame), 100 * frame["label"].mean())
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download toxicity corpora into datasets/raw/.")
    parser.add_argument("--download", nargs="+", choices=sorted(DOWNLOADERS), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    for name in args.download:
        print(f"{name}: {DOWNLOADERS[name]()}")


if __name__ == "__main__":
    main()
