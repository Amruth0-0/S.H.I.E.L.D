"""Tests for evaluation/asr_guard_validation.py (summaries only; no models)."""

import numpy as np

from evaluation.asr_guard_validation import (
    SAMPLE_RATE,
    cut,
    guard_reason_kind,
    noise_burst,
    summarise_cut,
    words_of,
)
from pipeline.asr_guard import AsrGuardConfig


def _row(text, logprob, guard, no_speech=0.1, target=None, hit=0):
    row = {"clip": "c", "corpus": "tess", "seconds": 1.0, "text": text,
           "avg_logprob": logprob, "no_speech_prob": no_speech, "guard": guard}
    if target:
        row |= {"target": target, "target_hit": hit}
    return row


def test_reason_kinds_and_words():
    assert guard_reason_kind(None) == "passed"
    assert guard_reason_kind("avg log-prob -1.05 < -1.00") == "logprob"
    assert guard_reason_kind("no-speech prob 0.90 > 0.80") == "no_speech"
    assert guard_reason_kind("word repeated 7x in a row") == "word_repeats"
    assert words_of("Door. Yes, sure!") == ["door", "yes", "sure"]


def test_summary_counts_rejections_and_looser_thresholds():
    rows = [
        _row("door.", -1.05, "logprob", target="door", hit=1),
        _row("bite.", -0.4, "passed", target="bite", hit=1),
        _row("", None, "empty", target="pool"),
        _row("x", None, "failed"),
    ]
    s = summarise_cut(rows, AsrGuardConfig(min_avg_logprob=-1.0, max_no_speech_prob=0.8))
    assert (s["n"], s["asr_failed"], s["empty"], s["with_text"], s["rejected"]) == (3, 1, 1, 2, 1)
    assert s["reject_rate"] == 0.5 and s["reasons"] == {"logprob": 1, "passed": 1}
    assert s["reject_rate_at"]["logprob>=-1.2,no_speech<=0.8"] == 0.0
    assert s["passed_rate"] == round(1 / 3, 4)
    assert s["target_word_recovered"] == round(2 / 3, 4)


def test_cut_pads_and_noise_level():
    audio = np.ones(SAMPLE_RATE, dtype=np.float32)
    piece = cut(audio, 0.25, 0.5)
    assert len(piece) == int(0.75 * SAMPLE_RATE) and piece[0] == 0.0
    burst = noise_burst(np.random.default_rng(0), -30.0, pink=True)
    pad = int(0.25 * SAMPLE_RATE)
    rms = np.sqrt(np.mean(burst[pad:-pad] ** 2))
    assert abs(20 * np.log10(rms) + 30.0) < 0.1
