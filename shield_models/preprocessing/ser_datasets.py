"""
ser_datasets.py
===============
RAVDESS + TESS preparation for SER v2 (wav2vec2-base layer 3 + MLP head).

Folder layout (``datasets/raw`` is git-ignored)::

    datasets/raw/ravdess/Actor_01/03-01-05-01-02-01-01.wav   # Audio_Speech_Actors_01-24.zip
    datasets/raw/tess/OAF_back_angry.wav                     # Borealis files (any sub-folders)

Download (only on request, see ``fetch``)::

    RAVDESS  https://zenodo.org/records/1188976  Audio_Speech_Actors_01-24.zip
             208,468,073 bytes, md5 bc696df654c87fed845eb13823edef8a, CC BY-NC-SA 4.0
    TESS     https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP2/E8H2MF
             2,800 WAV files, 281,330,024 bytes, CC BY-NC 4.0

Splits
------
- RAVDESS is split by **actor** (speaker-disjoint): ``RAVDESS_VAL_ACTORS`` and
  ``RAVDESS_TEST_ACTORS``; every other actor is training data.
- TESS has only two speakers, so a speaker-disjoint split is impossible. It is
  split by **word** instead (each of the 200 target words is in exactly one
  split, for both speakers and all emotions). TESS scores therefore measure
  neither speaker nor lexical generalisation well and are reported separately.

Labels (order = model output order, ``ser_w2v_meta.json``)::

    neutral, happy, sad, angry, fearful, disgust, surprised

RAVDESS "calm" is merged into neutral; TESS "ps" (pleasant surprise) is surprised.

Usage::

    python -m shield_models.preprocessing.ser_datasets manifest \\
        --ravdess datasets/raw/ravdess --tess datasets/raw/tess \\
        --out datasets/metadata/ser_manifest.csv
    python -m shield_models.preprocessing.ser_datasets fetch --corpus ravdess --out datasets/raw
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import re
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
LABELS = ("neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised")
SPLITS = ("train", "val", "test")

# RAVDESS file name: modality-channel-emotion-intensity-statement-repetition-actor.wav
# Modality 03 = audio-only, vocal channel 01 = speech.
_RAVDESS_RE = re.compile(r"^03-01-(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)\.wav$", re.IGNORECASE)
RAVDESS_EMOTIONS = {
    "01": "neutral", "02": "neutral",  # calm -> neutral (TESS has no calm)
    "03": "happy", "04": "sad", "05": "angry",
    "06": "fearful", "07": "disgust", "08": "surprised",
}
TESS_EMOTIONS = {
    "angry": "angry", "disgust": "disgust", "fear": "fearful", "happy": "happy",
    "neutral": "neutral", "ps": "surprised", "sad": "sad",
}

# Speaker-disjoint RAVDESS split (odd actor ids are male, even are female).
# Fixed lists so every run of the recipe uses the same speakers; see the
# README for how they were chosen.
RAVDESS_VAL_ACTORS = (5, 14)
RAVDESS_TEST_ACTORS = (1, 8, 11, 16, 21)

# TESS word split: fraction of the target words held out for val and test.
TESS_HOLDOUT_FRACTION = 0.13
SPLIT_SEED = 42

RAVDESS_URL = "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
RAVDESS_MD5 = "bc696df654c87fed845eb13823edef8a"
RAVDESS_SIZE = 208_468_073
TESS_DATASET_API = (
    "https://borealisdata.ca/api/datasets/:persistentId/?persistentId=doi:10.5683/SP2/E8H2MF"
)
TESS_FILE_API = "https://borealisdata.ca/api/access/datafile/{id}"


@dataclass(frozen=True)
class Clip:
    """One manifest row. ``path`` is relative to the data root."""

    path: str
    corpus: str
    speaker: str
    label: str
    split: str


# ─── Parsing ──────────────────────────────────────────────────────────────────

def parse_ravdess(name: str) -> Optional[Dict[str, str]]:
    """Return ``{"speaker", "label"}`` for a RAVDESS speech file name, else None."""
    m = _RAVDESS_RE.match(name)
    if not m:
        return None
    emotion, actor = m.group(1), m.group(5)
    if emotion not in RAVDESS_EMOTIONS:
        return None
    return {"speaker": f"ravdess_{int(actor):02d}", "label": RAVDESS_EMOTIONS[emotion]}


def parse_tess(name: str) -> Optional[Dict[str, str]]:
    """Return ``{"speaker", "label", "word"}`` for ``OAF_back_angry.wav``-style names."""
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) < 3 or parts[0].upper() not in ("OAF", "YAF"):
        return None
    emotion = parts[-1].lower()
    if emotion not in TESS_EMOTIONS:
        return None
    return {
        "speaker": f"tess_{parts[0].upper()}",
        "label": TESS_EMOTIONS[emotion],
        "word": "_".join(parts[1:-1]).lower(),
    }


# ─── Split assignment ─────────────────────────────────────────────────────────

def ravdess_split(speaker: str) -> str:
    actor = int(speaker.rsplit("_", 1)[1])
    if actor in RAVDESS_TEST_ACTORS:
        return "test"
    if actor in RAVDESS_VAL_ACTORS:
        return "val"
    return "train"


def tess_word_splits(words: Iterable[str], seed: int = SPLIT_SEED,
                     holdout: float = TESS_HOLDOUT_FRACTION) -> Dict[str, str]:
    """Assign each TESS target word to one split (deterministic for a seed)."""
    unique = sorted(set(words))
    random.Random(seed).shuffle(unique)
    n_hold = max(1, round(len(unique) * holdout)) if len(unique) >= 3 else 0
    out = {w: "train" for w in unique}
    for w in unique[:n_hold]:
        out[w] = "val"
    for w in unique[n_hold:2 * n_hold]:
        out[w] = "test"
    return out


def build_manifest(ravdess_dir: Optional[Path], tess_dir: Optional[Path],
                   root: Path, seed: int = SPLIT_SEED) -> List[Clip]:
    """Scan the corpus folders and return manifest rows sorted by path.

    Files whose names do not follow the corpus convention (e.g. the
    ``mock_*.wav`` placeholders) are skipped and counted in the log.
    """
    clips: List[Clip] = []
    skipped = 0
    if ravdess_dir is not None:
        for f in sorted(Path(ravdess_dir).rglob("*.wav")):
            info = parse_ravdess(f.name)
            if info is None:
                skipped += 1
                continue
            clips.append(Clip(_rel(f, root), "ravdess", info["speaker"], info["label"],
                              ravdess_split(info["speaker"])))
    if tess_dir is not None:
        tess = []
        for f in sorted(Path(tess_dir).rglob("*.wav")):
            info = parse_tess(f.name)
            if info is None:
                skipped += 1
                continue
            tess.append((f, info))
        splits = tess_word_splits((i["word"] for _, i in tess), seed=seed)
        clips.extend(Clip(_rel(f, root), "tess", i["speaker"], i["label"], splits[i["word"]])
                     for f, i in tess)
    if skipped:
        logger.warning("Skipped %d .wav files that are not RAVDESS/TESS corpus files.", skipped)
    return sorted(clips, key=lambda c: c.path)


def _rel(path: Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


def check_disjoint(clips: Sequence[Clip]) -> None:
    """Raise if a RAVDESS speaker appears in more than one split."""
    seen: Dict[str, str] = {}
    for c in clips:
        if c.corpus != "ravdess":
            continue
        prev = seen.setdefault(c.speaker, c.split)
        if prev != c.split:
            raise ValueError(f"Speaker {c.speaker} is in both {prev} and {c.split}.")


# ─── Manifest I/O ─────────────────────────────────────────────────────────────

FIELDS = ("path", "corpus", "speaker", "label", "split")


def write_manifest(clips: Sequence[Clip], out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for c in clips:
            w.writerow(asdict(c))
    return out


def read_manifest(path: Path, split: Optional[str] = None) -> List[Clip]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [Clip(**{k: r[k] for k in FIELDS}) for r in csv.DictReader(fh)]
    unknown = {r.label for r in rows} - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {path}: {sorted(unknown)}")
    return [r for r in rows if split is None or r.split == split]


def summarise(clips: Sequence[Clip]) -> Dict[str, Dict[str, int]]:
    """Clip counts per ``split`` → ``corpus`` (and speakers per split)."""
    out: Dict[str, Dict[str, int]] = {}
    for s in SPLITS:
        rows = [c for c in clips if c.split == s]
        out[s] = {
            "total": len(rows),
            "ravdess": sum(c.corpus == "ravdess" for c in rows),
            "tess": sum(c.corpus == "tess" for c in rows),
            "ravdess_speakers": len({c.speaker for c in rows if c.corpus == "ravdess"}),
        }
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ─── Audio loading ────────────────────────────────────────────────────────────

def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a WAV as mono float32 in [-1, 1], resampled to ``sample_rate``.

    RAVDESS is 48 kHz and TESS 24.414 kHz; both are resampled with a
    polyphase filter (``scipy.signal.resample_poly``).
    """
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != sample_rate:
        ratio = Fraction(sample_rate, sr).limit_denominator(1000)
        audio = resample_poly(audio, ratio.numerator, ratio.denominator).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


# ─── Download (explicit only) ─────────────────────────────────────────────────

def _download(url: str, target: Path, size: Optional[int] = None) -> Path:
    """Download ``url`` to ``target`` via ``target.part``, resuming a partial file."""
    target = Path(target)
    if target.exists() and (size is None or target.stat().st_size == size):
        return target
    part = target.with_name(target.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req) as resp, open(part, "ab" if done else "wb") as fh:
        if done and resp.status != 206:  # server ignored the range: start over
            fh.truncate(0)
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            fh.write(block)
    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"{part} has {part.stat().st_size} bytes, expected {size}; rerun to resume.")
    part.rename(target)
    return target


def fetch_ravdess(out_root: Path) -> Path:
    """Download (resumable, md5-checked) and unpack RAVDESS speech audio into ``out_root/ravdess``."""
    dest = Path(out_root) / "ravdess"
    dest.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s (208 MB) ...", RAVDESS_URL)
    zip_path = _download(RAVDESS_URL, Path(out_root) / "Audio_Speech_Actors_01-24.zip", RAVDESS_SIZE)
    h = hashlib.md5()
    with open(zip_path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != RAVDESS_MD5:
        raise RuntimeError(f"{zip_path} md5 {h.hexdigest()} != {RAVDESS_MD5}; delete it and retry.")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return dest


def fetch_tess(out_root: Path, workers: int = 4) -> Path:
    """Download the 2,800 TESS WAV files from Borealis into ``out_root/tess`` (resumable)."""
    from concurrent.futures import ThreadPoolExecutor

    dest = Path(out_root) / "tess"
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(TESS_DATASET_API) as resp:
        files = json.load(resp)["data"]["latestVersion"]["files"]
    jobs = [(TESS_FILE_API.format(id=e["dataFile"]["id"]), dest / e["dataFile"]["filename"],
             e["dataFile"]["filesize"]) for e in files]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda job: _download(*job), jobs))
    return dest


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="RAVDESS + TESS preparation for SER v2")
    sub = parser.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest", help="Write the split manifest CSV.")
    m.add_argument("--ravdess", type=Path, default=Path("datasets/raw/ravdess"))
    m.add_argument("--tess", type=Path, default=Path("datasets/raw/tess"))
    m.add_argument("--root", type=Path, default=Path("datasets/raw"),
                   help="Manifest paths are written relative to this folder.")
    m.add_argument("--out", type=Path, default=Path("datasets/metadata/ser_manifest.csv"))
    m.add_argument("--seed", type=int, default=SPLIT_SEED)

    f = sub.add_parser("fetch", help="Download a corpus (network, ~200-300 MB).")
    f.add_argument("--corpus", choices=("ravdess", "tess"), required=True)
    f.add_argument("--out", type=Path, default=Path("datasets/raw"))

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "fetch":
        path = fetch_ravdess(args.out) if args.corpus == "ravdess" else fetch_tess(args.out)
        print(f"{args.corpus} -> {path}")
        return

    clips = build_manifest(
        args.ravdess if args.ravdess.exists() else None,
        args.tess if args.tess.exists() else None,
        args.root, seed=args.seed,
    )
    if not clips:
        parser.error("No RAVDESS/TESS files found; see the module docstring for download steps.")
    check_disjoint(clips)
    write_manifest(clips, args.out)
    print(json.dumps({"manifest": str(args.out), "splits": summarise(clips)}, indent=2))


if __name__ == "__main__":
    main()
