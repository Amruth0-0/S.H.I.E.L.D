"""
freeze_live_set.py
==================
Validate, freeze and verify the live-style toxicity evaluation set.

The set is test-only. Freezing records a SHA-256 for every recording and annotation file in
``FROZEN_MANIFEST.json``; every evaluation script loads the set through ``load_live_set()``,
which refuses to run if the set is not frozen or any file changed since. That makes
"frozen before any improvement work" checkable rather than a promise.

Checks at freeze time:
  - required columns present, labels are 0/1, every audio file exists
  - every speaker in clips.csv has a consent record in speakers.csv
  - no ground-truth transcript appears in the training corpus (text leakage); the training
    corpora are text-only, so no live-set speaker can appear in fine-tuning data

Usage:
    python -m shield_models.live_eval.freeze_live_set --freeze
    python -m shield_models.live_eval.freeze_live_set --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd

from shield_models.preprocessing.text_preprocessing import TextPreprocessor

LIVE_DIR = Path(__file__).resolve().parent
RECORDINGS_DIR = LIVE_DIR / "recordings"
CLIPS_CSV = LIVE_DIR / "annotations" / "clips.csv"
SPEAKERS_CSV = LIVE_DIR / "annotations" / "speakers.csv"
MANIFEST_PATH = LIVE_DIR / "FROZEN_MANIFEST.json"
TRAINING_CORPUS_DIR = Path("datasets/processed/toxicity")

CLIP_COLUMNS = ["clip_id", "audio_file", "speaker_ids", "n_speakers", "accents", "noise_condition", "mic",
                "speech_style", "transcript_gt", "toxic_label", "annotator", "notes"]
SPEAKER_COLUMNS = ["speaker_id", "accent", "first_language", "consent_form_id", "consent_date", "consent_scope"]


class LiveSetError(RuntimeError):
    """The live-style set is missing, invalid, unfrozen or modified after freezing."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_annotations() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not CLIPS_CSV.exists() or not SPEAKERS_CSV.exists():
        raise LiveSetError(f"Expected {CLIPS_CSV} and {SPEAKERS_CSV} (copy the *_template.csv files).")
    clips = pd.read_csv(CLIPS_CSV, keep_default_na=False, dtype={"toxic_label": str})
    speakers = pd.read_csv(SPEAKERS_CSV, keep_default_na=False)
    return clips, speakers


def validate(clips: pd.DataFrame, speakers: pd.DataFrame) -> List[str]:
    """Return a list of problems; empty means the set can be frozen."""
    problems = [f"clips.csv missing column {c}" for c in CLIP_COLUMNS if c not in clips.columns]
    problems += [f"speakers.csv missing column {c}" for c in SPEAKER_COLUMNS if c not in speakers.columns]
    if problems:
        return problems
    if clips["clip_id"].duplicated().any():
        problems.append("duplicate clip_id values")
    bad_labels = clips[~clips["toxic_label"].isin(["0", "1"])]
    problems += [f"{r.clip_id}: toxic_label must be 0 or 1" for r in bad_labels.itertuples()]
    problems += [f"{r.clip_id}: missing audio {r.audio_file}" for r in clips.itertuples()
                 if not (RECORDINGS_DIR / r.audio_file).exists()]
    problems += [f"{r.clip_id}: empty transcript_gt" for r in clips.itertuples() if not r.transcript_gt.strip()]
    consented = set(speakers.loc[speakers["consent_form_id"].str.strip() != "", "speaker_id"])
    for r in clips.itertuples():
        missing = [s for s in r.speaker_ids.split(";") if s and s not in consented]
        problems += [f"{r.clip_id}: speaker {s} has no consent record" for s in missing]
    return problems


def leakage(clips: pd.DataFrame) -> List[str]:
    """Clip ids whose cleaned ground-truth transcript appears in the training corpus."""
    if not TRAINING_CORPUS_DIR.exists():
        return []
    cleaner = TextPreprocessor()
    corpus = set()
    for split in ("train", "val"):
        path = TRAINING_CORPUS_DIR / f"{split}.csv"
        if path.exists():
            corpus |= set(pd.read_csv(path, keep_default_na=False)["text"])
    return [r.clip_id for r in clips.itertuples() if cleaner.clean(r.transcript_gt) in corpus]


def file_hashes(clips: pd.DataFrame) -> Dict[str, str]:
    files = [CLIPS_CSV, SPEAKERS_CSV] + [RECORDINGS_DIR / f for f in clips["audio_file"]]
    return {str(p.relative_to(LIVE_DIR)): sha256(p) for p in files}


def freeze(force: bool = False) -> Dict:
    if MANIFEST_PATH.exists() and not force:
        raise LiveSetError(f"{MANIFEST_PATH.name} already exists; the set is frozen. Use --verify.")
    clips, speakers = read_annotations()
    problems = validate(clips, speakers)
    leaked = leakage(clips)
    problems += [f"{cid}: transcript appears in the training corpus" for cid in leaked]
    if problems:
        raise LiveSetError("Cannot freeze:\n  " + "\n  ".join(problems))
    manifest = {
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "test-only; never used for training, tuning, calibration or threshold selection",
        "n_clips": int(len(clips)),
        "n_toxic": int((clips["toxic_label"] == "1").sum()),
        "speakers": sorted({s for ids in clips["speaker_ids"] for s in ids.split(";") if s}),
        "noise_conditions": clips["noise_condition"].value_counts().to_dict(),
        "files": file_hashes(clips),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return manifest


def verify() -> Dict:
    if not MANIFEST_PATH.exists():
        raise LiveSetError("The live-style set is not frozen yet; run --freeze first.")
    manifest = json.loads(MANIFEST_PATH.read_text())
    clips, _ = read_annotations()
    current = file_hashes(clips)
    changed = sorted(k for k in set(manifest["files"]) | set(current) if manifest["files"].get(k) != current.get(k))
    if changed:
        raise LiveSetError(f"Live-style set changed since it was frozen: {changed}")
    return manifest


def load_live_set() -> pd.DataFrame:
    """Load the frozen set (verifying hashes) with ``toxic_label`` as int and an absolute ``audio_path``."""
    verify()
    clips, _ = read_annotations()
    clips["toxic_label"] = clips["toxic_label"].astype(int)
    clips["audio_path"] = [str(RECORDINGS_DIR / f) for f in clips["audio_file"]]
    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or verify the live-style evaluation set.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--verify", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-freeze (only before any results exist).")
    args = parser.parse_args()
    manifest = freeze(args.force) if args.freeze else verify()
    print(f"OK: {manifest['n_clips']} clips ({manifest['n_toxic']} toxic), "
          f"{len(manifest['speakers'])} speakers, frozen at {manifest['frozen_at']}")


if __name__ == "__main__":
    main()
