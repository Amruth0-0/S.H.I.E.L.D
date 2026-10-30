"""
asr_guard_validation.py
───────────────────────
How often the Whisper hallucination guard (``pipeline/asr_guard.py``) rejects
**real** short utterances, measured on the **validation** splits only
(decisions.md D22): RAVDESS/TESS ``val`` and the CREMA-D validation actors
(``ser_cremad_val.csv``, speakers disjoint from the frozen live test set,
checked by ``live_trigger.load_val_clips``). The frozen 584-clip set is never
read here.

Live transcript mode (D22) shows every utterance, so short replies such as
"ok" or "yes sure" must survive the guard. The validation corpora have no such
replies, so short utterances are cut from real speech instead. Each clip is
levelled (loudest 0.5 s chunk at −20 dBFS, as in ``vad_validation``), then
cut three ways:

- ``full``  — the whole clip (TESS "Say the word …", RAVDESS and CREMA-D sentences);
- ``last2`` — its last two words ("word bite", "the door");
- ``last1`` — its last word alone ("bite", "door"), 0.3–0.8 s of speech.

Two negative sets show what a looser guard would let through, since every
text Whisper returns on them is a hallucination: ``reversed_last1`` (the
``last1`` cut played backwards: speech-like, but no words) and ``noise``
(white and pink noise bursts of 0.75–2 s at −40, −30 and −20 dBFS RMS, one per
fourth clip). Here the share of inputs whose text passes the guard is reported
(``passed_rate``), at the same alternative thresholds.

Word boundaries come from faster-whisper word timestamps on the full clip.
Each cut gets 0.25 s of silence on both sides (an utterance window starts and
ends on a 250 ms slot). It is then transcribed by the live ASR service
(``ModerationPipeline.transcribe``) and checked with ``check_transcript`` at
the configured thresholds. All of this speech is real, so every rejection is a
false rejection. The report also gives the reject rate under a few looser
log-prob / no-speech thresholds, and the decode-confidence percentiles, so a
change can be judged without re-running.

Usage (from ``backend/``)::

    PYTHONPATH=..:. venv/bin/python -m evaluation.asr_guard_validation \\
        --manifest SER_MANIFEST.csv ../datasets/metadata/ser_cremad_val.csv \\
        --data-root ../datasets/raw --live-annotations ../datasets/raw/live_eval/annotations.csv \\
        --out asr_guard_validation.json [--limit 300]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.settings import settings  # noqa: E402
from pipeline.asr_guard import AsrGuardConfig, check_transcript  # noqa: E402

SAMPLE_RATE = 16_000
PAD_SECONDS = 0.25
CUTS = ("full", "last2", "last1")
#: Non-speech inputs the guard exists for: every Whisper text on them is a hallucination.
NEGATIVES = ("reversed_last1", "noise")
NOISE_DBFS = (-40.0, -30.0, -20.0)
#: Looser thresholds reported for comparison only (min avg log-prob, max no-speech prob).
ALTERNATIVES = ((-1.0, 0.8), (-1.2, 0.8), (-1.5, 0.8), (-1.0, 0.9), (-1.5, 0.9))
_WORD = re.compile(r"[a-z0-9']+")


def words_of(text: str) -> List[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


def guard_reason_kind(reason: Optional[str]) -> str:
    """Short name of a ``check_transcript`` reason (``logprob``, ``no_speech``, …)."""
    if reason is None:
        return "passed"
    for key, kind in (("repeated", "word_repeats"), ("compression", "compression"),
                      ("log-prob", "logprob"), ("no-speech", "no_speech")):
        if key in reason:
            return kind
    return "other"


def summarise_cut(rows: Sequence[Dict], base: AsrGuardConfig) -> Dict:
    """Reject rates of one cut, at the configured and the alternative thresholds."""
    failed = sum(1 for r in rows if r["guard"] == "failed")
    rows = [r for r in rows if r["guard"] != "failed"]
    n = len(rows)
    with_text = [r for r in rows if r["text"].strip()]
    kinds = Counter(r["guard"] for r in with_text)
    alternatives, passed_at = {}, {}
    for logprob, no_speech in ALTERNATIVES:
        cfg = replace(base, min_avg_logprob=logprob, max_no_speech_prob=no_speech)
        rejected = sum(1 for r in with_text if check_transcript(_result(r), cfg) is not None)
        key = f"logprob>={logprob:g},no_speech<={no_speech:g}"
        alternatives[key] = round(rejected / len(with_text), 4) if with_text else None
        passed_at[key] = round((len(with_text) - rejected) / n, 4) if n else None

    def pct(key: str) -> Dict:
        values = [r[key] for r in with_text if r[key] is not None]
        if not values:
            return {}
        return {f"p{q}": round(float(np.percentile(values, q)), 3) for q in (1, 5, 50, 95, 99)}

    n_text = len(with_text)
    rejected = sum(1 for r in with_text if r["guard"] != "passed")
    hits = [r for r in rows if r.get("target")]
    return {
        "n": n,
        "asr_failed": failed,
        "empty": n - n_text,
        "with_text": n_text,
        "rejected": rejected,
        "reject_rate": round(rejected / n_text, 4) if n_text else None,
        "reasons": dict(kinds),
        "target_word_recovered": round(sum(r["target_hit"] for r in hits) / len(hits), 4) if hits else None,
        "duration_s": {"p50": round(float(np.median([r["seconds"] for r in rows])), 2)} if rows else {},
        "avg_logprob": pct("avg_logprob"),
        "no_speech_prob": pct("no_speech_prob"),
        "reject_rate_at": alternatives,
        "passed_rate": round((n_text - rejected) / n, 4) if n else None,
        "passed_rate_at": passed_at,
    }


def _result(row: Dict):
    from pipeline.asr_service import ASRResult  # noqa: PLC0415

    return ASRResult(transcript=row["text"], success=True, fallback=False, latency_ms=0.0,
                     avg_logprob=row["avg_logprob"], no_speech_prob=row["no_speech_prob"])


def word_spans(model, audio: np.ndarray) -> List[tuple[float, float, str]]:
    """(start, end, word) of every word faster-whisper finds in ``audio``."""
    from pipeline.asr_service import FasterWhisperASRService  # noqa: PLC0415

    segments, _ = model.transcribe(audio, word_timestamps=True, **FasterWhisperASRService.DECODE_OPTIONS)
    return [(w.start, w.end, w.word) for seg in segments for w in (seg.words or [])]


def cut(audio: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    pad = np.zeros(int(PAD_SECONDS * SAMPLE_RATE), dtype=np.float32)
    piece = audio[max(0, int(start_s * SAMPLE_RATE)):int(end_s * SAMPLE_RATE)]
    return np.concatenate([pad, piece, pad])


def noise_burst(rng, dbfs: float, pink: bool) -> np.ndarray:
    """0.75–2 s of white or pink noise at ``dbfs`` RMS, padded like a cut."""
    n = int(rng.uniform(0.75, 2.0) * SAMPLE_RATE)
    noise = rng.standard_normal(n)
    if pink:  # 1/f power: scale the spectrum by 1/sqrt(f)
        spectrum = np.fft.rfft(noise)
        spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
        noise = np.fft.irfft(spectrum, n)
    noise *= 10 ** (dbfs / 20.0) / (np.sqrt(np.mean(noise ** 2)) or 1.0)
    return cut(noise.astype(np.float32), 0.0, n / SAMPLE_RATE)


def to_pcm(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


async def measure(runtime, clips, audios) -> Dict[str, List[Dict]]:
    asr = runtime.pipeline._asr  # noqa: SLF001 — the live service, for its loaded model
    asr.load()
    await runtime.pipeline.transcribe(to_pcm(audios[0]), SAMPLE_RATE)  # warm-up, not counted
    rows: Dict[str, List[Dict]] = {c: [] for c in CUTS + NEGATIVES}
    rng = np.random.default_rng(22)
    for i, (clip, audio) in enumerate(zip(clips, audios)):
        spans = word_spans(asr._model, audio)  # noqa: SLF001
        pieces = {"full": (audio, None)}
        if len(spans) >= 2:
            pieces["last2"] = (cut(audio, spans[-2][0] - 0.05, spans[-1][1] + 0.05), None)
        if spans:
            target = words_of(spans[-1][2])
            pieces["last1"] = (cut(audio, spans[-1][0] - 0.05, spans[-1][1] + 0.05), target[-1] if target else None)
            pieces["reversed_last1"] = (pieces["last1"][0][::-1].copy(), None)
        if i % 4 == 0:
            pieces["noise"] = (noise_burst(rng, NOISE_DBFS[(i // 4) % len(NOISE_DBFS)], pink=(i // 4) % 2 == 1), None)
        for name, (piece, target) in pieces.items():
            result = await runtime.pipeline.transcribe(to_pcm(piece), SAMPLE_RATE)
            text = "" if result.fallback else result.transcript
            row = {
                "clip": clip.path, "corpus": clip.corpus, "seconds": round(len(piece) / SAMPLE_RATE, 2),
                "text": text, "avg_logprob": result.avg_logprob, "no_speech_prob": result.no_speech_prob,
                "guard": "failed" if result.fallback
                else guard_reason_kind(check_transcript(result)) if text.strip() else "empty",
            }
            if target:
                row["target"] = target
                row["target_hit"] = int(target in words_of(text))
            rows[name].append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} / {len(clips)} clips", flush=True)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    from evaluation.vad_validation import load_levelled  # noqa: PLC0415
    from pipeline.factory import build_runtime_from_settings  # noqa: PLC0415
    from shield_models.ser.live_trigger import load_val_clips  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--manifest", type=Path, nargs="+", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--live-annotations", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="Evenly spaced subset of clips (0 = all).")
    args = p.parse_args(argv)

    clips = load_val_clips(args.manifest, args.live_annotations)
    if args.limit and len(clips) > args.limit:
        clips = clips[::len(clips) // args.limit][:args.limit]
    print(f"{len(clips)} validation clips: "
          + ", ".join(f"{c} {sum(1 for x in clips if x.corpus == c)}" for c in sorted({x.corpus for x in clips})))
    audios = load_levelled(clips, args.data_root)
    os.environ.setdefault("PIPELINE_MODE", "real")
    runtime = build_runtime_from_settings()
    if not runtime.ready:
        raise RuntimeError(f"Pipeline not ready: {runtime.failure_summary()}")
    try:
        rows = asyncio.run(measure(runtime, clips, audios))
    finally:
        if runtime.executor is not None:
            runtime.executor.shutdown(wait=False)

    base = AsrGuardConfig.from_settings()
    report = {
        "clips": len(clips),
        "engine": settings.ASR_ENGINE,
        "guard": base.__dict__,
        "cuts": {name: summarise_cut(r, base) for name, r in rows.items()},
        "accepted_hallucinations": [
            {k: x[k] for k in ("clip", "text", "avg_logprob", "no_speech_prob")}
            for name in NEGATIVES for x in rows[name] if x["guard"] == "passed"
        ][:40],
        "by_corpus": {
            corpus: {name: summarise_cut([x for x in r if x["corpus"] == corpus], base) for name, r in rows.items()}
            for corpus in sorted({c.corpus for c in clips})
        },
        "rejected_examples": [
            {k: x[k] for k in ("clip", "text", "avg_logprob", "no_speech_prob", "guard")}
            for name in CUTS for x in rows[name] if x["guard"] not in ("passed", "empty", "failed")
        ][:40],
    }
    args.out.write_text(json.dumps(report, indent=2))
    for name, s in report["cuts"].items():
        print(f"{name}: n={s['n']} empty={s['empty']} rejected={s['rejected']} "
              f"({s['reject_rate']}) passed_rate={s['passed_rate']} reasons={s['reasons']} "
              f"target_hit={s['target_word_recovered']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
