"""
public_test_set.py
──────────────────
Build the live test set for ``live_eval.py`` from public corpora instead of
team recordings:

- **CREMA-D** (91 actors, ODbL): acted emotional speech with clean sentences.
  NEU → calm_clean, ANG → angry_clean, FEA → fearful, SAD → sad,
  HAP → happy, DIS → disgust.
- **MuTox** English devtest (Meta, MIT): natural toxic and non-toxic speech
  from web audio, emotion unlabelled → natural_toxic / natural_clean.

Inputs are the folders produced when the corpora were fetched (see
``shield_models/live_eval/README.md``):

- ``--cremad DIR``: ``AudioWAV/<actor>_<sentence>_<emotion>_<level>.wav``
- ``--mutox DIR``: ``clips/mutox_<id>.wav`` plus ``selected.csv``
  (columns file, id, label, transcript, url, start_ms, end_ms, ...)

Output (``--out``, default ``datasets/raw/live_eval``): ``clips/`` with files
named ``<speaker>_<mic>_<noise>_<category>_<NN>.wav`` (16 kHz mono 16-bit),
``annotations.csv`` in the ``live_eval.py`` format, and ``sources.csv`` mapping
every clip to its original file, corpus and licence.

    PYTHONPATH=..:. venv/bin/python -m evaluation.public_test_set \\
        --cremad ../datasets/raw/sources/cremad --mutox ../datasets/raw/sources/mutox
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from evaluation.live_eval import ANNOTATION_FIELDS, UNKNOWN_EMOTION

SR = 16_000

CREMAD_SENTENCES = {
    "IEO": "It's eleven o'clock",
    "TIE": "That is exactly what happened",
    "IOM": "I'm on my way to the meeting",
    "IWW": "I wonder what this is about",
    "TAI": "The airplane is almost full",
    "MTI": "Maybe tomorrow it will be cold",
    "IWL": "I would like a new alarm clock",
    "ITH": "I think I have a doctor's appointment",
    "DFA": "Don't forget a jacket",
    "ITS": "I think I've seen this before",
    "TSI": "The surface is slick",
    "WSI": "We'll stop in a couple of minutes",
}
# CREMA-D emotion code -> (category, emotion label)
CREMAD_EMOTIONS = {
    "NEU": ("calm_clean", "neutral"),
    "ANG": ("angry_clean", "angry"),
    "FEA": ("fearful", "fearful"),
    "SAD": ("sad", "sad"),
    "HAP": ("happy", "happy"),
    "DIS": ("disgust", "disgust"),
}
SOURCE_FIELDS = ("file", "corpus", "original", "licence", "url", "start_ms", "end_ms", "note")


def _write_clip(src: Path, dest: Path) -> None:
    """Copy as 16 kHz mono 16-bit PCM (resampling/downmixing if needed)."""
    import soundfile as sf  # noqa: PLC0415

    info = sf.info(str(src))
    if info.samplerate == SR and info.channels == 1 and info.subtype == "PCM_16":
        shutil.copyfile(src, dest)
        return
    audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        import librosa  # noqa: PLC0415

        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    sf.write(str(dest), np.clip(audio, -1.0, 1.0), SR, subtype="PCM_16")


def cremad_rows(cremad_dir: Path) -> Iterable[tuple[Path, dict, dict]]:
    """Yield (source wav, annotation without file, source info) per CREMA-D clip."""
    for wav in sorted((cremad_dir / "AudioWAV").glob("*.wav")):
        parts = wav.stem.split("_")
        if len(parts) != 4 or parts[1] not in CREMAD_SENTENCES or parts[2] not in CREMAD_EMOTIONS:
            continue
        actor, sentence, emo, level = parts
        category, emotion = CREMAD_EMOTIONS[emo]
        yield wav, {
            "speaker": f"crema{actor}", "transcript": CREMAD_SENTENCES[sentence],
            "emotion": emotion, "toxic": "0", "mic": "studio", "noise": "quiet",
            "_category": category,
        }, {
            "corpus": "CREMA-D", "original": wav.name, "licence": "ODbL-1.0 / DbCL-1.0",
            "url": "https://github.com/CheyneyComputerScience/CREMA-D", "start_ms": "", "end_ms": "",
            "note": f"intensity {level}",
        }


def mutox_rows(mutox_dir: Path) -> Iterable[tuple[Path, dict, dict]]:
    """Yield (source wav, annotation without file, source info) per fetched MuTox clip."""
    with (mutox_dir / "selected.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            wav = mutox_dir / "clips" / row["file"]
            if not wav.is_file():
                continue
            source = "".join(ch for ch in row["id"].split("_")[0].lower() if ch.isalnum())[:8]
            toxic = row["label"].strip()
            yield wav, {
                "speaker": f"mx{source}", "transcript": row["transcript"].strip(),
                "emotion": UNKNOWN_EMOTION, "toxic": toxic, "mic": "web", "noise": "natural",
                "_category": "natural_toxic" if toxic == "1" else "natural_clean",
            }, {
                "corpus": "MuTox", "original": row["id"], "licence": "MIT",
                "url": row.get("url", ""), "start_ms": row.get("start_ms", ""),
                "end_ms": row.get("end_ms", ""), "note": row.get("toxicity_types", ""),
            }


def build(out_dir: Path, sources: Iterable[tuple[Path, dict, dict]], replace: bool = False) -> dict:
    """Write clips/, annotations.csv and sources.csv; return counts per category."""
    clips = out_dir / "clips"
    if (out_dir / "annotations.csv").exists() and not replace:
        raise FileExistsError(f"{out_dir / 'annotations.csv'} exists; pass --replace to rebuild")
    if replace and clips.is_dir():
        shutil.rmtree(clips)
    clips.mkdir(parents=True, exist_ok=True)

    counters: dict[tuple[str, str], int] = defaultdict(int)
    counts: dict[str, int] = defaultdict(int)
    annotations, provenance = [], []
    for src, ann, info in sources:
        category = ann.pop("_category")
        key = (ann["speaker"], category)
        counters[key] += 1
        name = f"{ann['speaker']}_{ann['mic']}_{ann['noise']}_{category}_{counters[key]:02d}.wav"
        _write_clip(src, clips / name)
        annotations.append({"file": name, **ann})
        provenance.append({"file": name, **info})
        counts[category] += 1

    with (out_dir / "annotations.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ANNOTATION_FIELDS)
        w.writeheader()
        w.writerows(annotations)
    with (out_dir / "sources.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SOURCE_FIELDS)
        w.writeheader()
        w.writerows(provenance)
    return dict(counts)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the live test set from CREMA-D and MuTox.")
    parser.add_argument("--cremad", type=Path, help="CREMA-D folder (with AudioWAV/).")
    parser.add_argument("--mutox", type=Path, help="Fetched MuTox folder (clips/ + selected.csv).")
    parser.add_argument("--out", type=Path, default=Path("../datasets/raw/live_eval"))
    parser.add_argument("--replace", action="store_true", help="Overwrite an existing test set.")
    args = parser.parse_args(argv)
    if not args.cremad and not args.mutox:
        parser.error("give --cremad and/or --mutox")

    def sources():
        if args.cremad:
            yield from cremad_rows(args.cremad)
        if args.mutox:
            yield from mutox_rows(args.mutox)

    counts = build(args.out, sources(), replace=args.replace)
    total = sum(counts.values())
    print(f"Wrote {total} clips to {args.out}:")
    for cat, n in sorted(counts.items()):
        print(f"  {cat:14s} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
