"""
Streaming partial transcripts (D23, ``PIPELINE_PARTIAL_ASR``).

While an utterance is open the segmenter offers the audio so far; a masked or
muted partial is sent to the shell early, and the whole-utterance decision is
never weaker than it.  Slot and job helpers are shared with
``test_asr_segmentation`` (slot s = 250 ms filled with byte s).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from config.settings import settings
from services.inference_worker import (
    SessionInferenceWorker,
    UtteranceSegmenter,
    build_chunk_decision,
    build_segmenter,
    keep_applied_action,
    run_partial,
    should_emit,
    should_persist,
)
from evaluation.decision_latency import Decision, analyze, utterance_muteable_fraction
from pipeline.asr_service import ASRResult, MockASRService
from pipeline.moderation_pipeline import ModerationPipeline
from pipeline.toxicity_service import MockToxicityInference, ToxicityResult
from tests.test_asr_fallback import _calm
from tests.test_asr_segmentation import SLOT, _job, _range, _Recorder, _ser, _wait_for


def _partial_segmenter(mode="triggered", fallback=False) -> UtteranceSegmenter:
    # Utterances end after 2 silent slots, are cut at 16; partials from 6 slots, every 4.
    return UtteranceSegmenter(2 * SLOT, 16 * SLOT, 2 * SLOT, fallback=fallback,
                              partial_mode=mode, partial_min_bytes=6 * SLOT, partial_interval_bytes=4 * SLOT)


def _speak(seg, first, last, triggered=True):
    """Feed slots first..last; return the slot numbers at which a partial was due (and started)."""
    due = []
    for end in range(first, last + 1):
        assert seg.on_speech(_job(end), _ser(True) if triggered else _calm(0.1)) is None
        request = seg.partial()
        if request is not None:
            due.append(end)
            seg.start_partial(request)
    return due


# ── Segmenter ──────────────────────────────────────────────────────────────────

def test_partials_follow_min_length_and_interval():
    seg = _partial_segmenter()
    # Utterance starts at slot 0 (job 1 covers slots 0–1): 6 slots at slot 5, then every 4.
    assert _speak(seg, 1, 13) == [5, 9, 13]


def test_partial_covers_the_audio_so_far():
    seg = _partial_segmenter()
    _speak(seg, 1, 4)
    seg.on_speech(_job(5), _ser(True))
    request = seg.partial()
    assert request.partial and _range(request) == (0, 5)
    assert request.audio == b"".join(bytes([s]) * SLOT for s in range(6))


def test_partials_off_and_untriggered_utterances():
    assert _speak(_partial_segmenter("off"), 1, 12) == []
    assert _speak(_partial_segmenter("triggered", fallback=True), 1, 12, triggered=False) == []
    seg = _partial_segmenter("all", fallback=True)
    assert _speak(seg, 1, 6, triggered=False) == [5]


def test_applied_partial_action_travels_on_the_final_request_only():
    seg = _partial_segmenter()
    _speak(seg, 1, 5)
    seg.record_partial("mute")
    seg.record_partial("mask")  # never lowered
    seg.record_partial("warn")  # not applied by the shell
    seg.on_silence(_job(5).end_byte)
    final = seg.on_silence(_job(7).end_byte)
    assert final is not None and not final.partial and final.applied_action == "mute"
    # The next utterance starts clean.
    _speak(seg, 20, 25)
    assert seg.on_silence(_job(27).end_byte).applied_action is None


def test_max_length_cut_resets_partials():
    seg = _partial_segmenter()
    assert _speak(seg, 1, 13) == [5, 9, 13]
    seg.record_partial("mask")
    cut = seg.on_speech(_job(15), _ser(True))
    assert cut is not None and cut.reason == "max_length" and cut.applied_action == "mask"
    # The next window starts at slot 14 (2 slots before the cut): its first partial is due at 6 slots, slot 19.
    assert _speak(seg, 16, 20) == [19]


def test_build_segmenter_reads_partial_settings(monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "utterance")
    monkeypatch.setattr(settings, "PIPELINE_PARTIAL_ASR", "triggered")
    monkeypatch.setattr(settings, "PIPELINE_PARTIAL_MIN_SECONDS", 1.5)
    monkeypatch.setattr(settings, "PIPELINE_PARTIAL_INTERVAL_SECONDS", 1.0)
    assert _speak(build_segmenter(), 1, 13) == [5, 9, 13]
    assert type(settings).model_fields["PIPELINE_PARTIAL_ASR"].default == "off"


# ── Decision rules ─────────────────────────────────────────────────────────────

@dataclass
class D:
    action: str
    reason: str = "Safe."


def _decision(action):
    return D(action)


def test_final_decision_is_never_below_an_applied_partial():
    kept = keep_applied_action(D("allow", "Transcript is safe."), "mute")
    assert kept.action == "mute" and "already muted" in kept.reason
    assert keep_applied_action(D("mute", "x"), "mask").action == "mute"
    assert keep_applied_action(D("warn", "x"), None).action == "warn"


def test_partials_are_never_persisted_or_sent_as_decisions(monkeypatch):
    monkeypatch.setattr(settings, "PERSIST_CLEAN_TRANSCRIPTS", True)
    seg = _partial_segmenter()
    _speak(seg, 1, 4)
    seg.on_speech(_job(5), _ser(True))
    request = seg.partial()
    assert not should_emit(_decision("mute"), request) and not should_persist(_decision("mute"), request)
    decision = SimpleNamespace(session_id="s", start_chunk_idx=0, end_chunk_idx=5, action="mute")
    assert build_chunk_decision(decision, request.job, partial=True)["partial"] is True
    assert "partial" not in build_chunk_decision(decision, request.job)


def test_run_partial_waits_while_busy():
    seg = _partial_segmenter()
    _speak(seg, 1, 4)
    seg.on_speech(_job(5), _ser(True))
    counts: list[str] = []
    pipeline = SimpleNamespace(asr_busy=True)
    result = asyncio.run(run_partial(pipeline, "s", seg, settings.SAMPLE_RATE, counts.append, queue_empty=True))
    assert result == (None, None) and counts == ["asr_partial_skipped"]
    # Still due on the next chunk once the worker is free.
    assert seg.partial() is not None


# ── Worker ─────────────────────────────────────────────────────────────────────

class _PrefixASR(MockASRService):
    """The insult is in the first 1.5 s; the whole utterance reads as an apology."""

    async def transcribe(self, pcm_bytes, sample_rate):
        text = "you absolute idiot" if len(pcm_bytes) <= 6 * SLOT else "you absolute idiot no sorry I mean it"
        return ASRResult(transcript=text, success=True, fallback=False, latency_ms=1.0,
                         avg_logprob=-0.2, no_speech_prob=0.01)


class _PrefixToxicity(MockToxicityInference):
    async def classify(self, text):
        toxic = not text.endswith("mean it")
        return ToxicityResult(label="toxic" if toxic else "safe", confidence=0.95, latency_ms=1.0)


def _worker(recorder) -> SessionInferenceWorker:
    class SlotSER:
        async def predict(self, pcm_bytes, sample_rate, trigger_threshold=0.6):
            return _ser(True)

    pipeline = ModerationPipeline(ser=SlotSER(), asr=_PrefixASR(), toxicity=_PrefixToxicity())
    return SessionInferenceWorker(
        session_id="partial_worker", pipeline=pipeline, send=recorder.send, persist=recorder.persist,
        count=recorder.count, queue_size=64, stale_after_s=120.0, sample_rate=settings.SAMPLE_RATE,
        segmenter=_partial_segmenter(), idle_flush_s=5.0,
    )


def test_worker_sends_early_mute_and_keeps_it(monkeypatch):
    async def scenario():
        recorder = _Recorder()
        worker = _worker(recorder)
        worker.start()
        try:
            for end in range(1, 9):  # one chunk at a time, so the queue is empty when a partial is due
                worker.submit(_job(end))
                await asyncio.sleep(0.03)
            for end in range(9, 12):
                worker.submit_silence(_job(end, speech=False))
            await _wait_for(lambda: [m for m in recorder.sent if m["type"] == "moderation_event"])
        finally:
            await worker.stop()
        return recorder

    recorder = asyncio.run(scenario())
    decisions = recorder.decisions()
    early, final = decisions[0], decisions[-1]
    assert early.get("partial") is True and (early["start_chunk_idx"], early["end_chunk_idx"]) == (0, 5)
    assert early["action"] == "mute"
    assert "partial" not in final and (final["start_chunk_idx"], final["end_chunk_idx"]) == (0, 8)
    # The whole sentence reads safe, but the shell already muted its start: the record says so.
    assert final["action"] == "mute"
    [event] = [m["payload"] for m in recorder.sent if m["type"] == "moderation_event"]
    assert event["action"] == "mute" and "already muted" in event["reason"]
    lines = [m["payload"] for m in recorder.sent if m["type"] == "transcript"]
    assert [line["partial"] for line in lines][-1] is False and lines[0]["partial"] is True
    assert len({line["id"] for line in lines}) == 1
    assert recorder.counts["partial_decisions_emitted"] >= 1
    assert recorder.counts["asr_partial_invocations"] >= 1


# ── decision_latency ───────────────────────────────────────────────────────────

SENT = {s: s * 0.25 for s in range(40)}


def test_utterance_share_credits_an_early_partial():
    # Utterance slots 4..15 (finished at 1.0 … 3.75 s). Final decision at 5.5 s; partial for 4..9 at 2.6 s.
    final = Decision(start_slot=4, end_slot=15, action="mute", received_at=5.5)
    early = Decision(start_slot=4, end_slot=9, action="mute", received_at=2.6, partial=True)
    # 2 s buffer: the final reaches only slots finished after 3.5 s (15); the partial all of 4..9.
    assert utterance_muteable_fraction([final], SENT, 2.0) == pytest.approx(1 / 12)
    assert utterance_muteable_fraction([final, early], SENT, 2.0) == pytest.approx(7 / 12)
    report = analyze([final, early], SENT, [2.0])
    assert report.decisions == 1 and report.partial_decisions == 1 and report.flagged_utterances == 1
    outcome = report.buffers[0]
    assert outcome.mean_muteable_pct == pytest.approx(100 * 1 / 12, abs=0.1)
    assert outcome.flagged_muteable_pct == pytest.approx(100 * 7 / 12, abs=0.1)


# ── live_eval ──────────────────────────────────────────────────────────────────

def test_live_eval_counts_partials_but_keeps_final_text(monkeypatch):
    from evaluation.live_eval import run_clip
    from tests.test_live_eval import _AlwaysSpeech, _pipeline, _tone

    monkeypatch.setattr(settings, "PIPELINE_PARTIAL_ASR", "triggered")
    pcm = (_tone(3.0) * 32767).astype("<i2").tobytes()
    run = asyncio.run(run_clip(_pipeline(), pcm, "live_eval_partial", vad=_AlwaysSpeech()))
    # 3 s utterance: partials at 1.5 s and 2.5 s of audio, then the final at the end of the clip.
    assert run.asr_partial_calls == 2 and run.asr_calls == 3
    assert run.partial_decisions == 2 and run.action in ("mask", "mute")
    assert len(run.decisions) == 1 and len(run.shown) == 1 and run.utterances == 1

