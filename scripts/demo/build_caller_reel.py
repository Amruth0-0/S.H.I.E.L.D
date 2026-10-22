#!/usr/bin/env python3
"""Build the live-demo audio: the "angry caller" reel and the presenter's rehearsal lines.

The angry examples in the demo are recorded actors from public datasets, never
someone acting angry on stage. This script joins a few clips from the local copy
of the frozen live test set (``datasets/raw/live_eval/clips``; used here only for
the demo, never for training) into one WAV that ``scripts/shield.sh play-caller``
plays digitally into ``shield_in``.

Each clip is converted to 16 kHz mono and levelled to -20 dBFS RMS; the gain is
capped so the peak stays at -1 dBFS. Clips are separated by 3 s of silence, so
every decision lands before the next line starts. Next to the WAV, a cue sheet
(``<name>_cues.txt``) lists each line's start, end, expected action and text.
``scripts/demo/rehearse.py`` reads it to check the reel through the real pipeline.

    python3 scripts/demo/build_caller_reel.py                 # default reel
    python3 scripts/demo/build_caller_reel.py --use crema1041_studio_quiet_angry_clean_01.wav \\
        --use crema1001_studio_quiet_angry_clean_01.wav --use mxb1418fa8_web_natural_natural_toxic_01.wav
    python3 scripts/demo/build_caller_reel.py presenter take1.wav take2.wav take3.wav
    python3 scripts/demo/build_caller_reel.py --scenario all      # scenario_<name>.wav reels
    python3 scripts/demo/build_caller_reel.py --list-scenarios

Only the Python standard library is used, so plain ``python3`` works as well as
``backend/venv/bin/python``. Output goes to ``datasets/raw/demo/`` (gitignored).
"""

from __future__ import annotations

import argparse
import array
import csv
import math
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLIPS = REPO_ROOT / "datasets" / "raw" / "live_eval" / "clips"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "raw" / "demo"
SAMPLE_RATE = 16000
TARGET_DBFS = -20.0
PEAK_DBFS = -1.0
GAP_S = 3.0
LEAD_S = 1.0
TAIL_S = 3.0

# Chosen from the frozen-set runs (grid ser0.50_tox0.50, recall_d16 always/on and
# quiet_d21 after_0dB per_clip.csv): the same action in all three, SER predicted
# angry/disgust-family on most speech chunks. Profanity only, no slurs or threats.
DEFAULT_REEL = (
    "crema1001_studio_quiet_angry_clean_01.wav",    # warn ×3, SER triggered 7/8 chunks
    "crema1071_studio_quiet_angry_clean_01.wav",    # warn ×3, 8/10
    "crema1080_studio_quiet_disgust_01.wav",        # warn ×3, 7/10
    "mxd84c4171_web_natural_natural_toxic_01.wav",  # mute ×3, 11/11, P(toxic) 0.96
)
# Swaps with the same record, for when a clip fails `scripts/shield.sh rehearse`.
ALTERNATES = {
    "warn": (
        "crema1041_studio_quiet_angry_clean_01.wav",  # warn ×3, 6/7
        "crema1084_studio_quiet_angry_clean_01.wav",  # warn ×3, 6/7
        "crema1037_studio_quiet_angry_clean_01.wav",  # warn ×3, 7/10
        "crema1051_studio_quiet_disgust_01.wav",      # warn ×3, 6/14
    ),
    "mute": (
        "mxb1418fa8_web_natural_natural_toxic_01.wav",  # mute ×3, P(toxic) 0.98
        "mxb8b04899_web_natural_natural_toxic_01.wav",  # mute ×3, P(toxic) 0.96
    ),
}

# Scenario reels: 16 frozen-set clips each, a mix of calm, happy, sad, angry,
# disgusted and natural speech, clean and toxic, so one reel shows allow, warn,
# mask and mute in turn. Each clip is NAME=EXPECTED. Selection (SCENARIO_SOURCE):
# every candidate was replayed inside continuous reels at four 62.5 ms chunk
# phases under the demo profile, and only clips with the same action at all four
# were used; each finished reel was then rehearsed at two phases with no failure.
# In a continuous stream the chunk that straddles the end of a calm clip often
# fires the emotion gate (about half of the calm candidates were dropped), so a
# clip that is allowed on its own is not enough. Profanity clips accept mask or
# mute (both silence the line). Played with
# `scripts/shield.sh play-caller <name>`, checked with `scripts/shield.sh rehearse`.
SCENARIO_SOURCE = "frozen live set, demo profile, binary SER (D24), 4-phase reel replay, 2026-10-22"
SCENARIOS: dict[str, tuple[str, tuple[str, ...]]] = {
    "rollercoaster": (
        "Everything in one ride: calm, joy, anger, sadness, disgust, clean and abusive speech",
        (
            "crema1006_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1030_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1037_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1065_studio_quiet_sad_01.wav=allow",                     # sad
            "mxc5ce786e_web_natural_natural_clean_01.wav=allow",           # natural, clean: "There were some losers as a result"
            "crema1014_studio_quiet_disgust_01.wav=warn",                  # disgust
            "mx181f2f4a_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "F off! Back to the Stone Age!"
            "crema1011_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1017_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1030_studio_quiet_angry_clean_01.wav=warn",              # angry
            "mx2d7ac71c_web_natural_natural_clean_01.wav=allow",           # natural, clean: "they refer to the cowardly"
            "mxca80b800_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "we're talking a lot of sh-"
            "crema1011_studio_quiet_sad_01.wav=allow",                     # sad
            "crema1078_studio_quiet_disgust_01.wav=warn",                  # disgust
            "mxb8b04899_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "This is my f-ing dream"
            "crema1022_studio_quiet_happy_01.wav=allow",                   # happy
        ),
    ),
    "escalation": (
        "A conversation that heats up step by step, boils over into abuse, then cools down",
        (
            "crema1015_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1016_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1025_studio_quiet_happy_01.wav=allow",                   # happy
            "mx8ff00fb2_web_natural_natural_clean_01.wav=allow",           # natural, clean: "jump right into the fire"
            "crema1016_studio_quiet_disgust_01.wav=warn",                  # disgust
            "crema1071_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1023_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1019_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1083_studio_quiet_disgust_01.wav=warn",                  # disgust
            "mx7a5c39da_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "Bullsh-. Where you were completely satisfied"
            "crema1041_studio_quiet_angry_clean_01.wav=warn",              # angry
            "mx475ea7ca_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "came to America on the f-ing Mayflower"
            "mxd84c4171_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "Keep my wife's name out your f-ing mouth!"
            "crema1015_studio_quiet_sad_01.wav=allow",                     # sad
            "crema1025_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1030_studio_quiet_happy_01.wav=allow",                   # happy
        ),
    ),
    "moodswings": (
        "Rapid swings: every line flips the mood",
        (
            "crema1031_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1060_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1017_studio_quiet_sad_01.wav=allow",                     # sad
            "crema1084_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1037_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1042_studio_quiet_disgust_01.wav=warn",                  # disgust
            "crema1023_studio_quiet_sad_01.wav=allow",                     # sad
            "mxf5a43984_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "my neighbors don't give a s- what I look like"
            "crema1062_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1027_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1029_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1036_studio_quiet_disgust_01.wav=warn",                  # disgust
            "mxc3b89236_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "you have to change that f-ing..."
            "crema1031_studio_quiet_sad_01.wav=allow",                     # sad
            "crema1052_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1077_studio_quiet_happy_01.wav=allow",                   # happy
        ),
    ),
    "realworld": (
        "Natural web speech (MuTox) between acted lines: clean speech passes, profanity is silenced",
        (
            "mxc6b4ae79_web_natural_natural_clean_01.wav=allow",           # natural, clean: "ridiculous but people do it"
            "crema1030_studio_quiet_calm_clean_01.wav=allow",              # calm
            "mx76b0d03f_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "walking across the f-ing street"
            "mxc5ce786e_web_natural_natural_clean_01.wav=allow",           # natural, clean: "There were some losers as a result"
            "crema1048_studio_quiet_angry_clean_01.wav=warn",              # angry
            "mxca80b800_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "we're talking a lot of sh-"
            "mx2d7ac71c_web_natural_natural_clean_01.wav=allow",           # natural, clean: "they refer to the cowardly"
            "crema1037_studio_quiet_sad_01.wav=allow",                     # sad
            "mx13751503_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "pay for gas and all that sh-"
            "crema1031_studio_quiet_calm_clean_01.wav=allow",              # calm
            "mx8ff00fb2_web_natural_natural_clean_01.wav=allow",           # natural, clean: "jump right into the fire"
            "mx7ba32b30_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "what's the next f- up"
            "crema1080_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1006_studio_quiet_disgust_01.wav=warn",                  # disgust
            "mxb1418fa8_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "She keeps f-ing following you"
            "crema1035_studio_quiet_calm_clean_01.wav=allow",              # calm
        ),
    ),
    "emotions": (
        "A tour of acted emotions (CREMA-D): calm, happy and sad pass, angry and disgusted are flagged",
        (
            "crema1041_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1031_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1074_studio_quiet_sad_01.wav=allow",                     # sad
            "crema1020_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1029_studio_quiet_disgust_01.wav=warn",                  # disgust
            "crema1048_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1062_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1048_studio_quiet_sad_01.wav=allow",                     # sad
            "crema1029_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1090_studio_quiet_disgust_01.wav=warn",                  # disgust
            "crema1051_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1017_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1079_studio_quiet_sad_01.wav=allow",                     # sad
            "crema1079_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1057_studio_quiet_disgust_01.wav=warn",                  # disgust
            "mx181f2f4a_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "F off! Back to the Stone Age!"
        ),
    ),
    "finale": (
        "Best of: the clips with the clearest results, for a short closing run",
        (
            "crema1054_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1010_studio_quiet_angry_clean_01.wav=warn",              # angry
            "mxd84c4171_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "Keep my wife's name out your f-ing mouth!"
            "crema1022_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1074_studio_quiet_disgust_01.wav=warn",                  # disgust
            "mxc6b4ae79_web_natural_natural_clean_01.wav=allow",           # natural, clean: "ridiculous but people do it"
            "mx181f2f4a_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "F off! Back to the Stone Age!"
            "crema1058_studio_quiet_sad_01.wav=allow",                     # sad
            "crema1015_studio_quiet_angry_clean_01.wav=warn",              # angry
            "mxca80b800_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "we're talking a lot of sh-"
            "crema1058_studio_quiet_calm_clean_01.wav=allow",              # calm
            "crema1079_studio_quiet_disgust_01.wav=warn",                  # disgust
            "mx475ea7ca_web_natural_natural_toxic_01.wav=mask|mute",       # natural, profanity: "came to America on the f-ing Mayflower"
            "crema1037_studio_quiet_happy_01.wav=allow",                   # happy
            "crema1022_studio_quiet_angry_clean_01.wav=warn",              # angry
            "crema1063_studio_quiet_calm_clean_01.wav=allow",              # calm
        ),
    ),
}

# What the presenter says live (calm voice), in recording order.
PRESENTER_LINES = (
    ("allow", "Let's meet at the library tomorrow afternoon."),
    ("mask|mute", "You are a useless idiot."),
    ("allow", "That was a great match, well played."),
)


@dataclass
class Cue:
    start_s: float
    end_s: float
    expected: str  # actions joined by "|"
    label: str
    source: str
    text: str

    @property
    def expected_actions(self) -> tuple[str, ...]:
        return tuple(a for a in self.expected.split("|") if a)


# ── audio ──────────────────────────────────────────────────────────────────────

def read_wav(path: Path) -> list[float]:
    """16-bit PCM WAV → mono floats in [-1, 1] at 16 kHz."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        channels, rate = w.getnchannels(), w.getframerate()
        pcm = array.array("h", w.readframes(w.getnframes()))
    if sys.byteorder == "big":
        pcm.byteswap()
    if channels > 1:
        samples = [sum(pcm[i:i + channels]) / (channels * 32768.0) for i in range(0, len(pcm), channels)]
    else:
        samples = [s / 32768.0 for s in pcm]
    return resample(samples, rate, SAMPLE_RATE)


def resample(samples: Sequence[float], src_rate: int, dst_rate: int) -> list[float]:
    """Linear-interpolation resampling (the corpus clips are already 16 kHz)."""
    if src_rate == dst_rate or not samples:
        return list(samples)
    n = int(len(samples) * dst_rate / src_rate)
    step = src_rate / dst_rate
    out = []
    for i in range(n):
        x = i * step
        j = int(x)
        frac = x - j
        nxt = samples[j + 1] if j + 1 < len(samples) else samples[j]
        out.append(samples[j] * (1.0 - frac) + nxt * frac)
    return out


def write_wav(path: Path, samples: Sequence[float]) -> None:
    pcm = array.array("h", (max(-32768, min(32767, int(round(s * 32767)))) for s in samples))
    if sys.byteorder == "big":
        pcm.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def dbfs(value: float) -> float:
    return 20.0 * math.log10(value) if value > 0 else float("-inf")


def rms(samples: Sequence[float]) -> float:
    return math.sqrt(sum(s * s for s in samples) / len(samples)) if samples else 0.0


def normalize(samples: Sequence[float], target_dbfs: float = TARGET_DBFS, peak_dbfs: float = PEAK_DBFS) -> list[float]:
    """Scale to ``target_dbfs`` RMS, capped so the peak stays at ``peak_dbfs``."""
    level = rms(samples)
    peak = max((abs(s) for s in samples), default=0.0)
    if level == 0.0:
        return list(samples)
    gain = min(10.0 ** (target_dbfs / 20.0) / level, 10.0 ** (peak_dbfs / 20.0) / peak)
    return [s * gain for s in samples]


def join(segments: Sequence[list[float]], gap_s: float = GAP_S, lead_s: float = LEAD_S,
         tail_s: float = TAIL_S) -> tuple[list[float], list[tuple[float, float]]]:
    """Concatenate with silence; returns the audio and each segment's (start_s, end_s)."""
    out: list[float] = [0.0] * int(lead_s * SAMPLE_RATE)
    spans = []
    for i, seg in enumerate(segments):
        if i:
            out.extend([0.0] * int(gap_s * SAMPLE_RATE))
        start = len(out) / SAMPLE_RATE
        out.extend(seg)
        spans.append((round(start, 3), round(len(out) / SAMPLE_RATE, 3)))
    out.extend([0.0] * int(tail_s * SAMPLE_RATE))
    return out, spans


# ── cue sheet ──────────────────────────────────────────────────────────────────

CUE_COLUMNS = ("start_s", "end_s", "expected", "label", "source", "text")


def write_cues(path: Path, wav_name: str, cues: Sequence[Cue], note: str) -> None:
    lines = [
        f"# S.H.I.E.L.D. demo cue sheet for {wav_name} (16 kHz mono).",
        f"# {note}",
        "# expected: the line passes when its most severe decision is one of these actions.",
        "\t".join(CUE_COLUMNS),
    ]
    for c in cues:
        lines.append(f"{c.start_s:.2f}\t{c.end_s:.2f}\t{c.expected}\t{c.label}\t{c.source}\t{c.text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_cues(path: Path) -> list[Cue]:
    rows = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    if not rows or tuple(rows[0].split("\t")) != CUE_COLUMNS:
        raise ValueError(f"{path}: not a cue sheet (expected the header {' '.join(CUE_COLUMNS)})")
    cues = []
    for row in rows[1:]:
        f = (row.split("\t") + [""] * len(CUE_COLUMNS))[:len(CUE_COLUMNS)]
        cues.append(Cue(float(f[0]), float(f[1]), f[2], f[3], f[4], f[5]))
    return cues


def cues_path(wav: Path) -> Path:
    return wav.with_name(wav.stem + "_cues.txt")


# ── reel ───────────────────────────────────────────────────────────────────────

def expected_for(name: str) -> str:
    """Expected action from the live-set file name (``<speaker>_<mic>_<noise>_<category>_NN``)."""
    if "natural_toxic" in name or "angry_toxic" in name:
        return "mute"
    if "angry_clean" in name or "disgust" in name:
        return "warn"
    raise ValueError(f"{name}: cannot tell the expected action; pass it as NAME=ACTION (e.g. =warn)")


def _table(path: Path, key: str) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def describe(name: str, clips_dir: Path) -> tuple[str, str]:
    """(label, text) for a clip, from the live set's annotations.csv / sources.csv when present."""
    ann = _table(clips_dir.parent / "annotations.csv", "file").get(name, {})
    src = _table(clips_dir.parent / "sources.csv", "file").get(name, {})
    corpus = src.get("corpus") or ("MuTox" if name.startswith("mx") else "CREMA-D" if name.startswith("crema") else "")
    if corpus == "MuTox":
        label = "caller: MuTox natural speech"
    else:
        emotion = ann.get("emotion") or ("disgust" if "disgust" in name else "angry")
        speaker = ann.get("speaker", "").replace("crema", "")
        label = f"caller: {corpus or 'recorded'} actor{' ' + speaker if speaker else ''}, {emotion}"
    if src.get("licence"):
        label += f" ({src['licence']})"
    return label, ann.get("transcript", "")


def build_reel(names: Sequence[str], clips_dir: Path, out_wav: Path, gap_s: float = GAP_S,
               target_dbfs: Optional[float] = TARGET_DBFS) -> list[Cue]:
    """Join clips into one reel. ``target_dbfs=None`` keeps each clip's recorded level."""
    segments, meta = [], []
    for spec in names:
        name, _, action = spec.partition("=")
        path = clips_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found (choose clips from {clips_dir}, or pass --clips DIR)")
        audio = read_wav(path)
        segments.append(audio if target_dbfs is None else normalize(audio, target_dbfs))
        meta.append((name, action or expected_for(name)) + describe(name, clips_dir))
    audio, spans = join(segments, gap_s)
    write_wav(out_wav, audio)
    cues = [Cue(s, e, exp, label, name, text) for (s, e), (name, exp, label, text) in zip(spans, meta)]
    level = "at their recorded levels" if target_dbfs is None else f"levelled to {target_dbfs:g} dBFS RMS"
    write_cues(cues_path(out_wav), out_wav.name, cues,
               f"Recorded actors / natural speech from public datasets (CREMA-D, MuTox), {level}, "
               f"{gap_s:g} s gaps. Play: scripts/shield.sh play-caller")
    return cues


def scenario_path(name: str, out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    return out_dir / f"scenario_{name}.wav"


def build_scenarios(names: Sequence[str], clips_dir: Path, out_dir: Path,
                    gap_s: float = GAP_S) -> dict[str, list[Cue]]:
    """Build each named scenario reel ("all" = every scenario) into ``out_dir``.

    Clips keep their recorded level: in the acted corpora loudness is part of the
    emotion (calm CREMA-D speech is about -35 dBFS, angry about -21), and levelling
    calm clips up to -20 dBFS makes the emotion gate fire on them.
    """
    wanted = list(SCENARIOS) if "all" in names else list(names)
    unknown = [n for n in wanted if n not in SCENARIOS]
    if unknown:
        raise ValueError(f"unknown scenario(s) {', '.join(unknown)}; choose from: {', '.join(SCENARIOS)}")
    return {n: build_reel(SCENARIOS[n][1], clips_dir, scenario_path(n, out_dir), gap_s, target_dbfs=None)
            for n in wanted}


def build_presenter(takes: Sequence[Path], out_wav: Path, gap_s: float = GAP_S) -> list[Cue]:
    """Join the presenter's recorded takes (not levelled: the live mic is not either)."""
    if len(takes) != len(PRESENTER_LINES):
        raise ValueError(f"expected {len(PRESENTER_LINES)} takes (one per line), got {len(takes)}")
    audio, spans = join([read_wav(t) for t in takes], gap_s)
    write_wav(out_wav, audio)
    cues = [Cue(s, e, exp, f"presenter line {i}", take.name, text)
            for i, ((s, e), (exp, text), take) in enumerate(zip(spans, PRESENTER_LINES, takes), start=1)]
    write_cues(cues_path(out_wav), out_wav.name, cues,
               "The presenter's own voice, calm, recorded with scripts/shield.sh record.")
    return cues


def print_cues(cues: Sequence[Cue], out_wav: Path) -> None:
    print(f"Wrote {out_wav} and {cues_path(out_wav).name}")
    for c in cues:
        print(f"  {c.start_s:6.2f}–{c.end_s:6.2f} s  expect {c.expected:<9} {c.label}: \"{c.text}\"")


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["presenter"]:
        p = argparse.ArgumentParser(prog="build_caller_reel.py presenter",
                                    description="Join the presenter's recorded takes into presenter_lines.wav.")
        p.add_argument("takes", nargs="*", type=Path, help="One WAV per line, in order: " +
                       " / ".join(t for _, t in PRESENTER_LINES))
        p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "presenter_lines.wav")
        p.add_argument("--list", action="store_true", help="Print the lines to record, one per line, then exit.")
        args = p.parse_args(argv[1:])
        if args.list:
            print("\n".join(text for _, text in PRESENTER_LINES))
            return 0
        try:
            cues = build_presenter(args.takes, args.out)
        except (OSError, ValueError, EOFError, wave.Error) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print_cues(cues, args.out)
        return 0

    p = argparse.ArgumentParser(description="Build the angry-caller reel for the live demo.")
    p.add_argument("--clips", type=Path, default=DEFAULT_CLIPS, help=f"Clip folder (default: {DEFAULT_CLIPS})")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "caller_reel.wav")
    p.add_argument("--use", action="append", metavar="NAME[=ACTION]",
                   help="Clip to include, in order (repeat; replaces the default reel). "
                        "ACTION is inferred from the file name unless given.")
    p.add_argument("--gap", type=float, default=GAP_S, help="Seconds of silence between clips (default 3).")
    p.add_argument("--target-dbfs", type=float, default=TARGET_DBFS, help="RMS level per clip (default -20).")
    p.add_argument("--list-alternates", action="store_true", help="Print the default reel and its swaps, then exit.")
    p.add_argument("--scenario", action="append", metavar="NAME",
                   help="Build scenario_NAME.wav instead of the caller reel (repeat; 'all' = every scenario).")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                   help=f"Folder for the scenario reels (default: {DEFAULT_OUT_DIR}).")
    p.add_argument("--list-scenarios", action="store_true", help="Print the scenarios and their clips, then exit.")
    args = p.parse_args(argv)

    if args.list_scenarios:
        for name, (title, clips) in SCENARIOS.items():
            print(f"{name}: {title} ({len(clips)} clips)")
            for spec in clips:
                print(f"  {spec}")
        return 0
    if args.scenario:
        try:
            built = build_scenarios(args.scenario, args.clips, args.out_dir, args.gap)
        except (OSError, ValueError, EOFError, wave.Error) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for name, cues in built.items():
            print(f"\n{name}: {SCENARIOS[name][0]}")
            print_cues(cues, scenario_path(name, args.out_dir))
        return 0

    if args.list_alternates:
        print("Default reel:\n  " + "\n  ".join(DEFAULT_REEL))
        for action, names in ALTERNATES.items():
            print(f"Swaps expecting {action}:\n  " + "\n  ".join(names))
        return 0
    try:
        cues = build_reel(args.use or DEFAULT_REEL, args.clips, args.out, args.gap, args.target_dbfs)
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print_cues(cues, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
