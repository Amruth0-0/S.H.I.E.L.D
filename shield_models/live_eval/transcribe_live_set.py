"""
transcribe_live_set.py
======================
Transcribe the frozen live-style set with faster-whisper and measure WER against the
ground-truth transcripts.

Writes ``live_eval/annotations/asr_<model>.csv`` with one row per clip:
``clip_id, asr_transcript, asr_latency_ms, wer, audio_seconds``. Downstream evaluation
scores both ``transcript_gt`` and ``asr_transcript`` so classifier error and ASR error
propagation can be separated.

Usage:
    python -m shield_models.live_eval.transcribe_live_set --model tiny
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jiwer
import pandas as pd

from shield_models.live_eval.freeze_live_set import LIVE_DIR, load_live_set
from shield_models.preprocessing.text_preprocessing import TextPreprocessor

_CLEANER = TextPreprocessor()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER after the same normalization the classifier applies (case/punctuation ignored)."""
    ref, hyp = _CLEANER.clean(reference), _CLEANER.clean(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def transcribe(model_size: str = "tiny", compute_type: str = "int8", beam_size: int = 1) -> Path:
    from faster_whisper import WhisperModel  # noqa: PLC0415

    clips = load_live_set()
    model = WhisperModel(model_size, device="cpu", compute_type=compute_type)
    rows = []
    for clip in clips.itertuples():
        start = time.perf_counter()
        segments, info = model.transcribe(clip.audio_path, language="en", beam_size=beam_size)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        rows.append({"clip_id": clip.clip_id, "asr_transcript": text,
                     "asr_latency_ms": (time.perf_counter() - start) * 1000.0,
                     "audio_seconds": info.duration, "wer": word_error_rate(clip.transcript_gt, text)})
    out = LIVE_DIR / "annotations" / f"asr_{model_size}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe the live-style set with faster-whisper.")
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--beam-size", type=int, default=1)
    args = parser.parse_args()
    out = transcribe(args.model, args.compute_type, args.beam_size)
    df = pd.read_csv(out)
    print(f"Wrote {out}: mean WER {df['wer'].mean():.3f}, p95 ASR latency {df['asr_latency_ms'].quantile(0.95):.0f} ms")


if __name__ == "__main__":
    main()
