"""
asr_guard.py
────────────
Hallucination guard between Whisper and the toxicity classifier.

Whisper sometimes "transcribes" clipped audio, noise or silence as degenerate
text — e.g. ``H-H-H-H-H-H-…`` — and DistilBERT may score that as toxic,
producing a false mute.  :func:`check_transcript` rejects such output so the
pipeline treats it as an empty transcript (no toxicity call).

Checks, in order (each threshold is a setting):

- **word repeats** — the same word more than ``max_word_repeats`` times in a
  row (``H-H-H-H-H-H``, ``the the the …``);
- **compression ratio** — ``len(text) / len(zlib(text))`` above
  ``max_compression_ratio`` (Whisper's own decode-failure test; catches long
  repeated phrases);
- **avg log-prob** — the decode's token-weighted mean log-probability below
  ``min_avg_logprob`` (Whisper's own decode-failure test);
- **no-speech probability** — above ``max_no_speech_prob``.

The last two need Whisper's segment data and are skipped when the ASR result
does not carry it (mocks, other engines).
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from typing import Optional

from config.settings import settings
from pipeline.asr_service import ASRResult

_WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class AsrGuardConfig:
    max_compression_ratio: float = settings.PIPELINE_ASR_MAX_COMPRESSION_RATIO
    min_avg_logprob: float = settings.PIPELINE_ASR_MIN_AVG_LOGPROB
    max_no_speech_prob: float = settings.PIPELINE_ASR_MAX_NO_SPEECH_PROB
    max_word_repeats: int = settings.PIPELINE_ASR_MAX_WORD_REPEATS

    @classmethod
    def from_settings(cls) -> "AsrGuardConfig":
        """Read the thresholds now (tests may monkeypatch settings)."""
        return cls(
            max_compression_ratio=settings.PIPELINE_ASR_MAX_COMPRESSION_RATIO,
            min_avg_logprob=settings.PIPELINE_ASR_MIN_AVG_LOGPROB,
            max_no_speech_prob=settings.PIPELINE_ASR_MAX_NO_SPEECH_PROB,
            max_word_repeats=settings.PIPELINE_ASR_MAX_WORD_REPEATS,
        )


def compression_ratio(text: str) -> float:
    """Whisper's repetition measure: raw bytes over zlib-compressed bytes."""
    raw = text.encode("utf-8")
    return len(raw) / len(zlib.compress(raw)) if raw else 0.0


def longest_word_run(text: str) -> int:
    """Length of the longest run of one word repeated back to back (case-insensitive)."""
    best = run = 0
    previous = None
    for word in _WORD_RE.findall(text.lower()):
        run = run + 1 if word == previous else 1
        previous = word
        best = max(best, run)
    return best


def check_transcript(result: ASRResult, config: Optional[AsrGuardConfig] = None) -> Optional[str]:
    """Return why ``result`` looks like a hallucination, or None if it passes.

    Empty transcripts pass (there is nothing to classify anyway).
    """
    config = config or AsrGuardConfig.from_settings()
    text = result.transcript.strip()
    if not text:
        return None

    run = longest_word_run(text)
    if run > config.max_word_repeats:
        return f"word repeated {run}x in a row"
    ratio = compression_ratio(text)
    if ratio > config.max_compression_ratio:
        return f"compression ratio {ratio:.2f} > {config.max_compression_ratio:.2f}"
    if result.avg_logprob is not None and result.avg_logprob < config.min_avg_logprob:
        return f"avg log-prob {result.avg_logprob:.2f} < {config.min_avg_logprob:.2f}"
    if result.no_speech_prob is not None and result.no_speech_prob > config.max_no_speech_prob:
        return f"no-speech prob {result.no_speech_prob:.2f} > {config.max_no_speech_prob:.2f}"
    return None
