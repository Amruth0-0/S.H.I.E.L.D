"""
live_trigger.py
===============
How often the SER gate sends an utterance to Whisper, simulated on the
validation split exactly as the live path chunks it.

The live backend cuts audio into 0.5 s chunks every 0.25 s
(``AudioChunker``), drops chunks the energy VAD calls silence (applied after
levelling the clip, see ``SPEECH_LEVEL_RMS``), runs SER on
every speech chunk, and transcribes an utterance if **any** of its chunks
triggers. A validation clip (one acted sentence) stands in for one utterance.

For each clip and each SER analysis window length ``L`` (the audio that
ends at the chunk's end, clamped at the clip start), the int8 model's
logits are computed once and cached. Trigger rules are then applied to the
per-chunk scores:

- ``single``  — chunk score >= threshold (the shipped rule)
- ``mean``    — score of the mean probability vector of the last ``n``
                speech chunks of the utterance >= threshold
- ``kofn``    — at least ``k`` of the last ``n`` speech chunks >= threshold

(``max`` of the last ``n`` chunks is not listed: with "any chunk triggers
the utterance" it equals ``single``.)

Reported per (condition, window, rule):

- ``utt_false_trigger`` — non-aggressive clips (neutral/happy/sad/surprised)
  sent to Whisper; ``utt_recall`` — angry/disgust/fearful clips sent, also
  per emotion and per corpus
- ``chunk_false_trigger`` / ``chunk_recall`` — the same per speech chunk
- ``first_trigger_s`` — median seconds from the clip start to the end of the
  first triggering chunk (aggressive clips that trigger)

Never run on the test split or the frozen live test set
(``evaluation.assert_tuning_split``). ``--manifest`` takes one or more
manifests; the out-of-domain CREMA-D one (``ser_datasets cremad-val``) is
additionally checked against the live test set's speakers
(``--live-annotations``), and the run is refused if one appears.

Usage::

    python -m shield_models.ser.live_trigger --manifest ser_manifest.csv --data-root datasets/raw \\
        --model shield_models/exported/ser_w2v_full_int8.onnx --windows 0.5 0.75 1.0 1.5 \\
        --out runs/ser/live_trigger_shipped.json
    python -m shield_models.ser.live_trigger --manifest datasets/metadata/ser_cremad_val.csv \\
        --model shield_models/exported/ser_w2v_full_int8.onnx --windows 1.5 \\
        --out runs/ser/live_trigger_cremad.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shield_models.preprocessing.ser_augment import apply_condition
from shield_models.preprocessing.ser_datasets import (
    LABELS, SAMPLE_RATE, Clip, check_speakers_disjoint, live_eval_speakers, load_audio, read_manifest,
)
from shield_models.ser.evaluation import TRIGGER_INDICES, OnnxSER, assert_tuning_split, softmax

logger = logging.getLogger(__name__)

# Live chunking (backend/config/settings.py CHUNK_DURATION_MS / CHUNK_OVERLAP_MS).
CHUNK_SECONDS = 0.5
HOP_SECONDS = 0.25
# backend/services/vad.py energy fallback: normalised RMS of the 0.5 s chunk.
VAD_RMS = 0.015
# Corpora are recorded at very different gains (most RAVDESS chunks are below
# VAD_RMS), so the VAD is applied after scaling a clip's loudest chunk to this
# RMS (-20 dBFS, ordinary speech into a laptop mic). SER normalises the
# waveform itself, so the gain changes which chunks count as speech, not logits.
SPEECH_LEVEL_RMS = 0.1
MIN_SAMPLES = 1_600
AGGRESSIVE = tuple(LABELS[i] for i in TRIGGER_INDICES)


def trigger_columns(n_outputs: int) -> List[int]:
    """Output columns whose max is the trigger score: P(aggressive) for the binary
    gate (2 outputs, decisions.md D24), else P(angry | disgust | fearful)."""
    return [1] if n_outputs == 2 else list(TRIGGER_INDICES)


# ─── Live stream simulation ───────────────────────────────────────────────────

def chunk_ends(n_samples: int, sample_rate: int = SAMPLE_RATE) -> List[int]:
    """End sample of every full 0.5 s chunk the live chunker emits (hop 0.25 s)."""
    size, hop = int(CHUNK_SECONDS * sample_rate), int(HOP_SECONDS * sample_rate)
    return list(range(size, n_samples + 1, hop))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2))) if len(x) else 0.0


def is_speech(chunk: np.ndarray, gain: float = 1.0) -> bool:
    """The backend's energy VAD (webrtcvad is not installed in the backend venv)."""
    return bool(gain * _rms(chunk) >= VAD_RMS)


def level_gain(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Gain that puts the clip's loudest live chunk at ``SPEECH_LEVEL_RMS``."""
    size = int(CHUNK_SECONDS * sample_rate)
    ends = chunk_ends(len(audio), sample_rate) or [len(audio)]
    loudest = max(_rms(audio[max(0, e - size):e]) for e in ends)
    return SPEECH_LEVEL_RMS / loudest if loudest > 0 else 1.0


def analysis_window(audio: np.ndarray, end: int, seconds: float,
                    sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """The last ``seconds`` of audio ending at ``end`` (shorter at the stream start)."""
    return audio[max(0, end - int(round(seconds * sample_rate))):end]


def stream_logits(runner: OnnxSER, audio: np.ndarray, windows: Sequence[float]
                  ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """(chunk end samples, speech mask, {window: (n_chunks, 7) logits, NaN for silence})."""
    ends = np.array(chunk_ends(len(audio)), dtype=np.int64)
    size = int(CHUNK_SECONDS * SAMPLE_RATE)
    gain = level_gain(audio)
    speech = np.array([is_speech(audio[e - size:e], gain) for e in ends], dtype=bool)
    out: Dict[str, np.ndarray] = {}
    for w in windows:
        rows = [runner.logits(analysis_window(audio, int(e), w)) if speech[i] else None
                for i, e in enumerate(ends)]
        width = next((len(r) for r in rows if r is not None), len(LABELS))
        logits = np.full((len(ends), width), np.nan)
        for i, r in enumerate(rows):
            if r is not None:
                logits[i] = r
        out[_wkey(w)] = logits
    return ends, speech, out


def _wkey(w: float) -> str:
    return f"{float(w):g}"


# ─── Trigger rules ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Rule:
    """``kind`` in {single, mean, kofn}; ``n`` chunks of history, ``k`` hits for kofn."""

    kind: str
    threshold: float
    n: int = 1
    k: int = 1

    @property
    def name(self) -> str:
        if self.kind == "single":
            return f"single@{self.threshold:.2f}"
        if self.kind == "mean":
            return f"mean{self.n}@{self.threshold:.2f}"
        return f"{self.k}of{self.n}@{self.threshold:.2f}"


def chunk_triggers(probs: np.ndarray, rule: Rule) -> np.ndarray:
    """Per speech chunk of one utterance (rows in stream order): did the rule fire?

    The history restarts with every utterance; a ``mean``/``kofn`` rule needs
    ``n`` speech chunks before it can fire.
    """
    probs = np.asarray(probs, dtype=np.float64)
    cols = trigger_columns(probs.shape[1])
    score = probs[:, cols].max(axis=1)
    fired = np.zeros(len(probs), dtype=bool)
    for i in range(len(probs)):
        if rule.kind == "single":
            fired[i] = score[i] >= rule.threshold
        elif i + 1 >= rule.n:
            window = slice(i + 1 - rule.n, i + 1)
            if rule.kind == "mean":
                fired[i] = probs[window].mean(0)[cols].max() >= rule.threshold
            elif rule.kind == "kofn":
                fired[i] = int(np.sum(score[window] >= rule.threshold)) >= rule.k
            else:
                raise ValueError(f"Unknown rule kind '{rule.kind}'")
    return fired


def default_rules(thresholds: Sequence[float] = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)) -> List[Rule]:
    rules: List[Rule] = []
    for t in thresholds:
        rules.append(Rule("single", t))
        for n in (2, 3, 4):
            rules.append(Rule("mean", t, n=n))
        rules += [Rule("kofn", t, n=3, k=2), Rule("kofn", t, n=4, k=3), Rule("kofn", t, n=2, k=2)]
    return rules


# ─── Metrics ──────────────────────────────────────────────────────────────────

def evaluate_rule(records: Sequence[Dict[str, Any]], window: str, rule: Rule,
                  temperature: float = 1.0) -> Dict[str, Any]:
    """Utterance- and chunk-level trigger rates of ``rule`` on cached clip records."""
    utt_fire, chunk_fire, chunk_aggr, utt_aggr, first, labels, corpora = [], [], [], [], [], [], []
    for r in records:
        speech = r["speech"]
        logits = r["logits"][window][speech]
        aggr = r["label"] in AGGRESSIVE
        fired = chunk_triggers(softmax(logits, temperature), rule) if len(logits) else np.zeros(0, bool)
        utt_fire.append(bool(fired.any()))
        utt_aggr.append(aggr)
        labels.append(r["label"])
        corpora.append(r["corpus"])
        chunk_fire.extend(fired.tolist())
        chunk_aggr.extend([aggr] * len(fired))
        if fired.any() and aggr:
            first.append(float(r["ends"][speech][int(np.argmax(fired))]) / SAMPLE_RATE)
    uf, ua = np.array(utt_fire), np.array(utt_aggr)
    cf, ca = np.array(chunk_fire, bool), np.array(chunk_aggr, bool)
    labels_a, corpora_a = np.array(labels), np.array(corpora)

    def rate(mask: np.ndarray, values: np.ndarray) -> Optional[float]:
        return round(float(values[mask].mean()), 4) if mask.any() else None

    out: Dict[str, Any] = {
        "rule": rule.name, "window": window,
        "utt_false_trigger": rate(~ua, uf), "utt_recall": rate(ua, uf),
        "chunk_false_trigger": rate(~ca, cf), "chunk_recall": rate(ca, cf),
        "first_trigger_s": round(float(np.median(first)), 3) if first else None,
        "per_emotion": {lab: rate(labels_a == lab, uf) for lab in LABELS},
    }
    for corpus in sorted(set(corpora)):
        m = corpora_a == corpus
        out[f"utt_false_trigger_{corpus}"] = rate(m & ~ua, uf)
        out[f"utt_recall_{corpus}"] = rate(m & ua, uf)
    return out


def summarise(records: Sequence[Dict[str, Any]], windows: Sequence[str], rules: Sequence[Rule],
              temperature: float = 1.0) -> List[Dict[str, Any]]:
    return [evaluate_rule(records, w, r, temperature) for w in windows for r in rules]


def pick(rows: Sequence[Dict[str, Any]], min_recall: float) -> Optional[Dict[str, Any]]:
    """Lowest utterance false-trigger rate among rows whose utterance recall >= ``min_recall``."""
    ok = [r for r in rows if r["utt_recall"] is not None and r["utt_recall"] >= min_recall]
    return min(ok, key=lambda r: (r["utt_false_trigger"], -r["utt_recall"])) if ok else None


# ─── Driver ───────────────────────────────────────────────────────────────────

def load_val_clips(manifests: Sequence[Path], live_annotations: Optional[Path]) -> List[Clip]:
    """Validation clips of every manifest, refused if any is not tuning-safe.

    CREMA-D clips also need the live test set's speaker list (it is built from
    CREMA-D): missing annotations or a shared speaker raise ``ValueError``.
    """
    clips = [c for m in manifests for c in read_manifest(m, split="val")]
    assert_tuning_split(clips, "val")
    if any(c.corpus == "cremad" for c in clips):
        if live_annotations is None or not Path(live_annotations).exists():
            raise ValueError("CREMA-D clips need --live-annotations (the live test set's "
                             "annotations.csv) to prove its speakers are excluded.")
        check_speakers_disjoint(clips, live_eval_speakers(live_annotations))
    return clips


def score_clips(runner: OnnxSER, clips: Sequence[Clip], data_root: Path, windows: Sequence[float],
                condition: str, seed: int, cache: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Per-clip stream logits for every window (cached as ``.npz`` when ``cache`` is set)."""
    key = hashlib.sha256("|".join(["levelled", runner.path.name, condition, str(seed),
                                   *map(_wkey, windows), *(c.path for c in clips)]).encode()).hexdigest()[:12]
    path = Path(cache) / f"stream_{runner.path.stem}_{condition}_{key}.npz" if cache else None
    if path is not None and path.exists():
        data = np.load(path, allow_pickle=True)
        return list(data["records"])
    records: List[Dict[str, Any]] = []
    # Progress is saved every 100 clips and resumed after an interruption (each clip
    # has its own RNG, so a resumed run gives the same records).
    partial = path.with_name(path.stem + ".partial.npz") if path is not None else None
    if partial is not None and partial.exists():
        records = list(np.load(partial, allow_pickle=True)["records"])
        logger.info("%s %s: resuming at %d/%d clips", runner.path.name, condition, len(records), len(clips))
    for i, clip in enumerate(clips):
        if i < len(records):
            continue
        if partial is not None and i and i % 100 == 0:
            partial.parent.mkdir(parents=True, exist_ok=True)
            np.savez(partial, records=np.array(records, dtype=object))
        audio = apply_condition(load_audio(Path(data_root) / clip.path), condition,
                                np.random.default_rng([seed, i]))
        ends, speech, logits = stream_logits(runner, audio, windows)
        records.append({"path": clip.path, "label": clip.label, "corpus": clip.corpus,
                        "ends": ends, "speech": speech, "logits": logits})
        if i % 100 == 0:
            logger.info("%s %s: %d/%d clips", runner.path.name, condition, i, len(clips))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, records=np.array(records, dtype=object))
        if partial is not None:
            partial.unlink(missing_ok=True)
    return records


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Live SER trigger rates on the validation split.")
    p.add_argument("--manifest", type=Path, nargs="+", required=True,
                   help="One or more manifests; only their 'val' rows are used.")
    p.add_argument("--live-annotations", type=Path,
                   default=Path("datasets/raw/live_eval/annotations.csv"),
                   help="Frozen live test set annotations; its speakers must not be in a manifest.")
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw"))
    p.add_argument("--model", type=Path, required=True, help="Full SER ONNX (int8 = what the backend runs).")
    p.add_argument("--windows", nargs="+", type=float, default=[0.5, 0.75, 1.0, 1.5])
    p.add_argument("--conditions", nargs="+", default=["clean", "both"])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--thresholds", nargs="+", type=float, default=None,
                   help="Trigger thresholds to sweep (default 0.40-0.70 in 0.05 steps).")
    p.add_argument("--min-recall", type=float, default=0.90,
                   help="Utterance recall floor for the 'best' row of each condition.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    clips = load_val_clips(args.manifest, args.live_annotations)
    runner = OnnxSER(args.model, args.threads)
    rules = default_rules(args.thresholds) if args.thresholds else default_rules()
    windows = [_wkey(w) for w in args.windows]
    result: Dict[str, Any] = {"model": args.model.name, "split": "val",
                              "manifests": [m.name for m in args.manifest], "n_clips": len(clips),
                              "temperature": args.temperature, "chunk_s": CHUNK_SECONDS,
                              "hop_s": HOP_SECONDS, "vad_rms": VAD_RMS, "conditions": {}}
    for cond in args.conditions:
        records = score_clips(runner, clips, args.data_root, args.windows, cond, args.seed, args.cache)
        rows = summarise(records, windows, rules, args.temperature)
        result["conditions"][cond] = {"rows": rows, "best": pick(rows, args.min_recall)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for cond, res in result["conditions"].items():
        print(cond, "best:", json.dumps(res["best"]))


if __name__ == "__main__":
    main()
