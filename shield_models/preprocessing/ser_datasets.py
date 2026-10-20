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

Out-of-domain validation (CREMA-D)
----------------------------------
RAVDESS + TESS validation clips come from the training corpora (same studios,
sentences, recording chain), so they flatter SER gate choices (see
inference-pipeline.md, *Short-window trigger*). ``cremad-val`` writes a
separate, validation-only manifest of CREMA-D clips whose actors are **not**
in the frozen live test set (``datasets/raw/live_eval/annotations.csv`` uses
50 of the 91 actors). It never touches the training manifest. CREMA-D has no surprised class; its
six labels map 1:1 (NEU neutral, HAP happy, SAD sad, ANG angry, FEA fearful,
DIS disgust). The 12 CREMA-D sentences are shared with the live test set, so
the split is speaker-disjoint, not lexically disjoint.

Usage::

    python -m shield_models.preprocessing.ser_datasets manifest \\
        --ravdess datasets/raw/ravdess --tess datasets/raw/tess \\
        --out datasets/metadata/ser_manifest.csv
    python -m shield_models.preprocessing.ser_datasets fetch --corpus ravdess --out datasets/raw
    python -m shield_models.preprocessing.ser_datasets cremad-val \\
        --file-list datasets/raw/sources/cremad/all_files.txt \\
        --live-annotations datasets/raw/live_eval/annotations.csv \\
        --out-dir datasets/raw/cremad_val --out datasets/metadata/ser_cremad_val.csv
    python -m shield_models.preprocessing.ser_datasets cremad-split \\
        --dirs datasets/raw/cremad_val datasets/raw/cremad_train \\
        --out datasets/metadata/ser_cremad_split.csv

Training on CREMA-D (``cremad-split``)
--------------------------------------
The binary aggression gate (decisions.md D24) also trains on CREMA-D: every
clip of the 41 actors outside the live test set (``cremad_val/`` plus the
rest of their clips in ``cremad_train/``), split by actor into train and
``CREMAD_SPLIT_VAL_ACTORS`` validation actors. The live test set's speakers are
refused, as for ``cremad-val``.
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

# CREMA-D file name: <actor>_<sentence>_<emotion>_<intensity>.wav (ODbL / DbCL).
_CREMAD_RE = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.wav$", re.IGNORECASE)
CREMAD_EMOTIONS = {
    "NEU": "neutral", "HAP": "happy", "SAD": "sad",
    "ANG": "angry", "FEA": "fearful", "DIS": "disgust",
}
CREMAD_MEDIA_URL = ("https://media.githubusercontent.com/media/"
                    "CheyneyComputerScience/CREMA-D/master/AudioWAV/")
# Clips per (actor, emotion), each a different sentence where possible.
CREMAD_VAL_PER_EMOTION = 3
# Actors of the 41 non-test CREMA-D speakers held out for validation by ``cremad-split``.
CREMAD_SPLIT_VAL_ACTORS = 11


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


# ─── CREMA-D out-of-domain validation ─────────────────────────────────────────

def parse_cremad(name: str) -> Optional[Dict[str, str]]:
    """Return ``{"speaker", "label", "sentence"}`` for ``1001_DFA_ANG_XX.wav``, else None.

    ``speaker`` uses the live test set's id format (``crema1001``).
    """
    m = _CREMAD_RE.match(Path(name).name)
    if not m or m.group(3).upper() not in CREMAD_EMOTIONS:
        return None
    return {"speaker": f"crema{m.group(1)}", "label": CREMAD_EMOTIONS[m.group(3).upper()],
            "sentence": m.group(2).upper()}


def live_eval_speakers(annotations: Path) -> set:
    """Speaker ids in the frozen live test set's ``annotations.csv``."""
    with open(annotations, newline="", encoding="utf-8") as fh:
        return {r["speaker"] for r in csv.DictReader(fh)}


def check_speakers_disjoint(clips: Sequence[Clip], excluded: Iterable[str]) -> None:
    """Raise if a clip's speaker is in ``excluded`` (the live test set's speakers)."""
    excluded = set(excluded)
    leaked = sorted({c.speaker for c in clips} & excluded)
    if leaked:
        raise ValueError(f"Speakers of the frozen live test set in a tuning manifest: {leaked[:5]}"
                         f"{' ...' if len(leaked) > 5 else ''}")


def select_cremad_val(files: Iterable[str], excluded: Iterable[str],
                      per_emotion: int = CREMAD_VAL_PER_EMOTION,
                      seed: int = SPLIT_SEED) -> List[str]:
    """Pick ``per_emotion`` clips per (held-out actor, emotion), distinct sentences first.

    ``files`` are CREMA-D WAV names (an ``AudioWAV/`` prefix is ignored);
    actors in ``excluded`` are dropped. Deterministic for a seed.
    """
    excluded = set(excluded)
    by: Dict[tuple, List[str]] = {}
    for f in sorted({Path(f.strip()).name for f in files if f.strip()}):
        info = parse_cremad(f)
        if info is None or info["speaker"] in excluded:
            continue
        by.setdefault((info["speaker"], info["label"]), []).append(f)
    rng = random.Random(seed)
    picked: List[str] = []
    for key in sorted(by):
        cands = list(by[key])
        rng.shuffle(cands)
        chosen: List[str] = []
        sentences: set = set()
        for f in cands:  # one clip per sentence, then fill from the rest
            if len(chosen) < per_emotion and parse_cremad(f)["sentence"] not in sentences:
                chosen.append(f)
                sentences.add(parse_cremad(f)["sentence"])
        chosen += [f for f in cands if f not in chosen][:per_emotion - len(chosen)]
        picked.extend(sorted(chosen))
    return picked


def build_cremad_val(cremad_dir: Path, root: Path, excluded: Iterable[str]) -> List[Clip]:
    """Validation-only manifest rows for the CREMA-D WAVs under ``cremad_dir``."""
    clips = []
    for f in sorted(Path(cremad_dir).rglob("*.wav")):
        info = parse_cremad(f.name)
        if info is not None:
            clips.append(Clip(_rel(f, root), "cremad", info["speaker"], info["label"], "val"))
    check_speakers_disjoint(clips, excluded)
    return clips


def build_cremad_split(cremad_dirs: Sequence[Path], root: Path, excluded: Iterable[str],
                       val_actors: int = CREMAD_SPLIT_VAL_ACTORS,
                       seed: int = SPLIT_SEED) -> List[Clip]:
    """Train/val manifest rows for every CREMA-D WAV under ``cremad_dirs``, split by actor.

    ``val_actors`` actors (seeded shuffle) go to ``val``, the rest to ``train``;
    a speaker in ``excluded`` (the frozen live test set) raises ``ValueError``.
    A file name found in two folders is listed once (first folder wins).
    """
    seen: Dict[str, Path] = {}
    for d in cremad_dirs:
        for f in sorted(Path(d).rglob("*.wav")):
            if parse_cremad(f.name) is not None:
                seen.setdefault(f.name, f)
    speakers = sorted({parse_cremad(n)["speaker"] for n in seen})
    if val_actors >= len(speakers):
        raise ValueError(f"{len(speakers)} actors cannot leave {val_actors} for validation.")
    order = list(speakers)
    random.Random(seed).shuffle(order)
    val = set(order[:val_actors])
    clips = []
    for name, f in sorted(seen.items()):
        info = parse_cremad(name)
        split = "val" if info["speaker"] in val else "train"
        clips.append(Clip(_rel(f, root), "cremad", info["speaker"], info["label"], split))
    check_speakers_disjoint(clips, excluded)
    return clips


def missing_cremad_files(files: Iterable[str], excluded: Iterable[str],
                         present: Iterable[str]) -> List[str]:
    """CREMA-D WAV names of non-excluded actors that are not in ``present`` (sorted)."""
    excluded, present = set(excluded), {Path(p).name for p in present}
    names = sorted({Path(f.strip()).name for f in files if f.strip()})
    return [n for n in names
            if (info := parse_cremad(n)) is not None and info["speaker"] not in excluded and n not in present]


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


def fetch_cremad_files(names: Sequence[str], dest: Path) -> Path:
    """Download the named CREMA-D WAVs from the CREMA-D GitHub LFS mirror into ``dest``."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        target = _download(CREMAD_MEDIA_URL + name, dest / name)
        with open(target, "rb") as fh:
            if fh.read(4) != b"RIFF":
                target.unlink()
                raise RuntimeError(f"{name} is not a WAV (LFS pointer or error page).")
        if i % 200 == 0:
            logger.info("CREMA-D %d/%d", i, len(names))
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

    c = sub.add_parser("cremad-val", help="Out-of-domain CREMA-D validation manifest "
                                          "(actors not in the live test set).")
    c.add_argument("--file-list", type=Path, default=Path("datasets/raw/sources/cremad/all_files.txt"),
                   help="CREMA-D WAV names, one per line (gh api repos/CheyneyComputerScience/"
                        "CREMA-D/git/trees/master?recursive=1).")
    c.add_argument("--live-annotations", type=Path,
                   default=Path("datasets/raw/live_eval/annotations.csv"))
    c.add_argument("--out-dir", type=Path, default=Path("datasets/raw/cremad_val"))
    c.add_argument("--root", type=Path, default=Path("datasets/raw"))
    c.add_argument("--out", type=Path, default=Path("datasets/metadata/ser_cremad_val.csv"))
    c.add_argument("--per-emotion", type=int, default=CREMAD_VAL_PER_EMOTION)
    c.add_argument("--seed", type=int, default=SPLIT_SEED)
    c.add_argument("--no-fetch", action="store_true", help="Only index WAVs already in --out-dir.")

    t = sub.add_parser("cremad-split", help="CREMA-D train/val manifest of the non-test actors, "
                                            "split by actor (WAVs already on disk).")
    t.add_argument("--dirs", type=Path, nargs="+",
                   default=[Path("datasets/raw/cremad_val"), Path("datasets/raw/cremad_train")])
    t.add_argument("--live-annotations", type=Path,
                   default=Path("datasets/raw/live_eval/annotations.csv"))
    t.add_argument("--root", type=Path, default=Path("datasets/raw"))
    t.add_argument("--out", type=Path, default=Path("datasets/metadata/ser_cremad_split.csv"))
    t.add_argument("--val-actors", type=int, default=CREMAD_SPLIT_VAL_ACTORS)
    t.add_argument("--seed", type=int, default=SPLIT_SEED)
    t.add_argument("--fetch", action="store_true",
                   help="First download the missing clips of the non-test actors into the last --dirs "
                        "folder (network, about 215 MB; ask before running).")
    t.add_argument("--file-list", type=Path, default=Path("datasets/raw/sources/cremad/all_files.txt"))

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "cremad-split":
        if not args.live_annotations.exists():
            parser.error(f"{args.live_annotations} not found: the live test set's speakers "
                         "must be known to exclude them.")
        excluded = live_eval_speakers(args.live_annotations)
        if args.fetch:
            present = [f.name for d in args.dirs if d.exists() for f in d.rglob("*.wav")]
            names = missing_cremad_files(args.file_list.read_text().splitlines(), excluded, present)
            logger.info("Fetching %d CREMA-D clips into %s", len(names), args.dirs[-1])
            fetch_cremad_files(names, args.dirs[-1])
        clips = build_cremad_split(args.dirs, args.root, excluded, args.val_actors, args.seed)
        write_manifest(clips, args.out)
        print(json.dumps({"manifest": str(args.out), "splits": summarise(clips)}, indent=2))
        return

    if args.cmd == "cremad-val":
        if not args.live_annotations.exists():
            parser.error(f"{args.live_annotations} not found: the live test set's speakers "
                         "must be known to exclude them.")
        excluded = live_eval_speakers(args.live_annotations)
        if not args.no_fetch:
            names = select_cremad_val(args.file_list.read_text().splitlines(), excluded,
                                      args.per_emotion, args.seed)
            fetch_cremad_files(names, args.out_dir)
        clips = build_cremad_val(args.out_dir, args.root, excluded)
        if not clips:
            parser.error(f"No CREMA-D WAVs in {args.out_dir}.")
        write_manifest(clips, args.out)
        counts = {lab: sum(c.label == lab for c in clips) for lab in LABELS}
        print(json.dumps({"manifest": str(args.out), "clips": len(clips),
                          "speakers": len({c.speaker for c in clips}),
                          "excluded_live_speakers": len(excluded), "labels": counts}, indent=2))
        return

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
