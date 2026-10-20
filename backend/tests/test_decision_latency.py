"""Tests for evaluation/decision_latency.py (analysis only; no models or server)."""

import numpy as np
import pytest

from evaluation.decision_latency import (
    SLOT_SAMPLES,
    Decision,
    analyze,
    decision_latency_s,
    format_report,
    muteable_fraction,
    synthetic_clip,
    to_frames,
    transcript_coverage,
)

# Slot s finishes (enters the shell buffer) at s * 0.25 s.
SENT = {s: s * 0.25 for s in range(40)}


def test_latency_is_measured_from_the_end_of_the_last_slot():
    d = Decision(start_slot=4, end_slot=7, action="mute", received_at=SENT[7] + 0.8)
    assert decision_latency_s(d, SENT) == pytest.approx(0.8)


def test_muteable_fraction_counts_slots_still_buffered():
    # Slots 4..7 finished at 1.0, 1.25, 1.5, 1.75 s; decision arrives at 2.55 s.
    d = Decision(start_slot=4, end_slot=7, action="mute", received_at=2.55)
    # 1 s buffer: slot s plays at sent+1.0 -> 2.0, 2.25, 2.5, 2.75 -> only slot 7 held.
    assert muteable_fraction(d, SENT, 1.0) == pytest.approx(0.25)
    # 2 s buffer: everything still held.
    assert muteable_fraction(d, SENT, 2.0) == pytest.approx(1.0)


def test_analyze_reports_in_time_share_and_recommends_smallest_buffer():
    # 20 decisions: 19 arrive 0.6 s after their last slot, one 1.8 s after.
    decisions = [
        Decision(start_slot=s, end_slot=s + 1, action="mute", received_at=SENT[s + 1] + 0.6)
        for s in range(19)
    ] + [Decision(start_slot=30, end_slot=31, action="mute", received_at=SENT[31] + 1.8)]
    report = analyze(decisions, SENT, buffers=[0.5, 1.0, 2.0])

    assert report.decisions == 20
    assert report.latency_ms["p50"] == pytest.approx(600.0)
    by_buffer = {b.buffer_s: b for b in report.buffers}
    assert by_buffer[0.5].in_time_pct == 0.0
    assert by_buffer[1.0].in_time_pct == 95.0
    assert by_buffer[2.0].in_time_pct == 100.0
    assert report.recommended_buffer_s == 1.0  # smallest with >= 95% in time
    assert "Smallest buffer" in format_report(report)


def test_no_decisions_is_reported_not_crashed():
    report = analyze([], SENT)
    assert report.decisions == 0
    assert report.recommended_buffer_s is None
    assert "never triggered" in report.note


def test_small_samples_are_flagged():
    decisions = [Decision(start_slot=0, end_slot=1, action="mute", received_at=SENT[1] + 0.3)]
    assert "Only 1 decisions" in analyze(decisions, SENT).note


def test_synthetic_clip_and_framing():
    audio = synthetic_clip(2.0)
    assert audio.dtype == np.float32 and len(audio) == 3 * 16_000
    frames = to_frames(audio)
    assert len(frames) == 12  # 3 s / 250 ms
    assert all(len(f) == SLOT_SAMPLES * 2 for f in frames)  # i16 bytes


def test_transcript_coverage_against_segmenter_utterances():
    shown = {"transcript_messages": 9, "transcripts_with_text": 8, "moderation_events_with_text": 2}
    counters = {"utterances": 10, "speech_chunks": 100, "asr_invocations": 12}
    cov = transcript_coverage(shown, counters)
    assert (cov["coverage"], cov["coverage_flagged_only"], cov["compute_savings"]) == (0.8, 0.2, 0.88)
    assert transcript_coverage(shown, {})["coverage"] is None
