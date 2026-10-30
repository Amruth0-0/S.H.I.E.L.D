"""
Calm-speech ASR fallback (D16, ``PIPELINE_ASR_FALLBACK``).

Untriggered utterances reach Whisper only with the fallback on; ``idle`` mode
admits them only when the session queue is empty and no ASR call is in flight.
Slot and job helpers are shared with ``test_asr_segmentation``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from config.settings import settings
from services.inference_worker import (
    AsrRequest,
    SessionInferenceWorker,
    UtteranceSegmenter,
    admit_request,
    build_segmenter,
    should_emit,
)
from pipeline.asr_service import MockASRService
from pipeline.moderation_pipeline import ModerationPipeline
from config.pipeline_config import PipelineConfig
from pipeline.ser_service import MockSERInference, SERResult, aggression_result
from pipeline.toxicity_service import MockToxicityInference
from tests.test_asr_segmentation import AUDIO, SLOT, _job, _range, _Recorder, _ser, _wait_for


def _fallback_segmenter() -> UtteranceSegmenter:
    return UtteranceSegmenter(2 * SLOT, 16 * SLOT, 2 * SLOT, fallback=True)


def _calm(aggression: float) -> SERResult:
    """Untriggered chunk: top-1 neutral, with ``aggression`` as P(angry)."""
    return SERResult(
        emotion="neutral", confidence=0.8, triggered=False, latency_ms=1.0,
        raw_scores={"neutral": 0.8, "angry": aggression, "disgust": aggression / 2},
    )


# ── aggression_result ──────────────────────────────────────────────────────────

def test_aggression_result_uses_strongest_aggression_probability():
    view = aggression_result(_calm(0.3))
    assert (view.emotion, view.confidence, view.triggered) == ("angry", 0.3, False)


def test_aggression_result_without_scores_ignores_calm_top1():
    assert aggression_result(_ser(False)).confidence == 0.0
    fear = SERResult(emotion="fear", confidence=0.4, triggered=False, latency_ms=1.0)
    assert aggression_result(fear).confidence == 0.4


def test_aggression_result_reads_the_binary_gate_score():
    """The binary SER head (D24) reports P(aggressive), not per-emotion scores."""
    calm = SERResult(emotion="non_aggressive", confidence=0.7, triggered=False, latency_ms=1.0,
                     raw_scores={"non_aggressive": 0.7, "aggressive": 0.3})
    view = aggression_result(calm)
    assert (view.emotion, view.confidence) == ("aggressive", 0.3)


# ── UtteranceSegmenter with fallback ───────────────────────────────────────────

def test_fallback_transcribes_untriggered_utterance():
    seg = _fallback_segmenter()
    for end in range(1, 7):
        assert seg.on_speech(_job(end), _calm(0.1 * end / 6)) is None
    assert seg.pending
    request = seg.on_silence(_job(8, speech=False).end_byte)

    assert request is not None and request.untriggered and request.reason == "utterance_end"
    assert request.audio == AUDIO[0:7 * SLOT]
    assert _range(request) == (0, 6)  # same seq-range semantics as a triggered window
    assert request.ser_result.emotion == "angry"
    assert request.ser_result.confidence == pytest.approx(0.1)
    assert not seg.pending


def test_fallback_keeps_triggered_utterances_triggered():
    seg = _fallback_segmenter()
    for end in range(1, 7):
        seg.on_speech(_job(end), _ser(end == 3) if end == 3 else _calm(0.2))
    request = seg.on_silence(_job(8, speech=False).end_byte)
    assert not request.untriggered and request.ser_result.triggered


def test_fallback_splits_long_calm_utterance_like_triggered_ones():
    seg = _fallback_segmenter()
    requests = [r for end in range(1, 25) if (r := seg.on_speech(_job(end), _calm(0.1))) is not None]
    requests.append(seg.flush())
    assert [r.reason for r in requests] == ["max_length", "flush"]
    assert all(r.untriggered for r in requests)
    assert requests[1].start_byte == 14 * SLOT


def test_without_fallback_untriggered_utterance_is_dropped():
    seg = UtteranceSegmenter(2 * SLOT, 16 * SLOT, 2 * SLOT)
    for end in range(1, 7):
        seg.on_speech(_job(end), _calm(0.1))
    assert not seg.pending and seg.flush() is None


@pytest.mark.parametrize("mode, fallback", [("off", False), ("always", True), ("idle", True)])
def test_build_segmenter_reads_fallback_mode(monkeypatch, mode, fallback):
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "utterance")
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", mode)
    seg = build_segmenter()
    seg.on_speech(_job(1), _calm(0.1))
    assert (seg.flush() is not None) is fallback


def test_fallback_defaults_to_idle_and_toxic_mask_off():
    assert type(settings).model_fields["PIPELINE_ASR_FALLBACK"].default == "idle"
    assert type(settings).model_fields["PIPELINE_TOXIC_MASK_IGNORES_EMOTION"].default is False


# ── admit_request: off / always / idle ─────────────────────────────────────────

def _request(untriggered: bool) -> AsrRequest:
    return AsrRequest(_job(4), AUDIO[0:5 * SLOT], 0, _calm(0.1), "utterance_end", untriggered=untriggered)


@pytest.mark.parametrize(
    "mode, queue_empty, asr_busy, admitted",
    [
        ("off", True, False, False),
        ("always", False, True, True),
        ("idle", True, False, True),
        ("idle", False, False, False),  # a chunk is waiting: protect live latency
        ("idle", True, True, False),  # another session's Whisper call is running
    ],
)
def test_admit_request_modes(monkeypatch, mode, queue_empty, asr_busy, admitted):
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", mode)
    counts: list[str] = []
    pipeline = SimpleNamespace(asr_busy=asr_busy)
    result = admit_request(_request(True), pipeline, counts.append, queue_empty)
    assert (result is not None) is admitted
    assert counts == (["utterances"] if admitted else ["utterances", "asr_fallback_skipped"])


@pytest.mark.parametrize("mode", ["off", "idle"])
def test_admit_request_never_blocks_triggered_windows(monkeypatch, mode):
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", mode)
    request = _request(False)
    assert admit_request(request, SimpleNamespace(asr_busy=True), queue_empty=False) is request
    assert admit_request(None, SimpleNamespace(asr_busy=False)) is None


def test_should_emit_drops_only_fallback_allows():
    allow, mask = SimpleNamespace(action="allow"), SimpleNamespace(action="mask")
    assert should_emit(allow, _request(False))
    assert not should_emit(allow, _request(True))
    assert should_emit(mask, _request(True))


# ── Pipeline: untriggered transcription and the in-flight flag ─────────────────

def test_pipeline_transcribes_untriggered_only_when_asked():
    seen: list[bool] = []

    class BusyProbeASR(MockASRService):
        async def transcribe(self, pcm_bytes, sample_rate):
            seen.append(pipeline.asr_busy)
            return await super().transcribe(pcm_bytes, sample_rate)

    pipeline = ModerationPipeline(
        ser=MockSERInference(),
        asr=BusyProbeASR(forced_transcript="hello", simulated_latency_ms=1.0),
        toxicity=MockToxicityInference(forced_label="safe", forced_confidence=0.9, simulated_latency_ms=1.0),
    )
    calm = aggression_result(_calm(0.1))

    async def run(flag: bool):
        return await pipeline.process(b"\0" * SLOT, "s", ser_result=calm, transcribe_untriggered=flag)

    assert asyncio.run(run(False)).transcript == ""
    assert seen == []
    decision = asyncio.run(run(True))
    assert decision.transcript == "hello" and decision.action == "allow"
    assert seen == [True] and not pipeline.asr_busy


# ── Worker ─────────────────────────────────────────────────────────────────────

def _fallback_worker(recorder, transcribed, label="toxic", confidence=0.80, toxic_first=True):
    class RecordingASR(MockASRService):
        async def transcribe(self, pcm_bytes, sample_rate):
            transcribed.append(pcm_bytes)
            return await super().transcribe(pcm_bytes, sample_rate)

    class SlotSER:
        async def predict(self, pcm_bytes, sample_rate, trigger_threshold=0.6):
            # Slots 20+ are angry; earlier slots are calm (P(angry) = 0.1).
            return _ser(True) if pcm_bytes[-1] >= 20 else _calm(0.1)

    pipeline = ModerationPipeline(
        ser=SlotSER(),
        asr=RecordingASR(forced_transcript="you are worthless", simulated_latency_ms=1.0),
        toxicity=MockToxicityInference(forced_label=label, forced_confidence=confidence, simulated_latency_ms=1.0),
        config=PipelineConfig(toxic_mask_ignores_emotion=toxic_first),
    )
    return SessionInferenceWorker(
        session_id="fallback_worker",
        pipeline=pipeline,
        send=recorder.send,
        persist=recorder.persist,
        count=recorder.count,
        queue_size=64,
        stale_after_s=120.0,
        sample_rate=settings.SAMPLE_RATE,
        segmenter=_fallback_segmenter(),
        idle_flush_s=5.0,
    )


async def _calm_utterance_then_pause(worker, first=1, last=6):
    for end in range(first, last + 1):
        worker.submit(_job(end))
    for end in range(last + 1, last + 4):
        worker.submit_silence(_job(end, speech=False))


@pytest.mark.parametrize("toxic_first, action", [(True, "mask"), (False, "warn")])
def test_worker_always_mode_acts_on_calm_insult(monkeypatch, toxic_first, action):
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", "always")

    async def scenario():
        recorder, transcribed = _Recorder(), []
        worker = _fallback_worker(recorder, transcribed, toxic_first=toxic_first)
        worker.start()
        try:
            await _calm_utterance_then_pause(worker)
            await _wait_for(lambda: recorder.decisions())
        finally:
            await worker.stop()
        return recorder, transcribed

    recorder, transcribed = asyncio.run(scenario())
    [decision] = recorder.decisions()
    # fusion = 0.4 × 0.1 + 0.6 × 0.80 = 0.52 < 0.55: only the toxicity-first rule masks it.
    assert decision["action"] == action
    assert (decision["start_chunk_idx"], decision["end_chunk_idx"]) == (0, 6)
    assert transcribed == [AUDIO[0:7 * SLOT]]
    assert recorder.counts["asr_fallback_invocations"] == 1
    assert recorder.counts["asr_invocations"] == 1


def test_worker_does_not_emit_fallback_allow(monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", "always")

    async def scenario():
        recorder, transcribed = _Recorder(), []
        worker = _fallback_worker(recorder, transcribed, label="safe", confidence=0.95)
        worker.start()
        try:
            await _calm_utterance_then_pause(worker)
            await _wait_for(lambda: transcribed)
            await asyncio.sleep(0.05)
        finally:
            await worker.stop()
        return recorder

    recorder = asyncio.run(scenario())
    assert recorder.decisions() == []
    assert recorder.counts["asr_fallback_invocations"] == 1
    assert "decisions_emitted" not in recorder.counts


def test_worker_idle_mode_skips_calm_utterance_while_chunks_wait(monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", "idle")

    async def scenario():
        recorder, transcribed = _Recorder(), []
        worker = _fallback_worker(recorder, transcribed)
        worker.start()
        try:
            # Everything is queued before the worker runs: when the calm utterance
            # ends, the angry one is still waiting, so the fallback yields to it.
            await _calm_utterance_then_pause(worker, 1, 6)
            await _calm_utterance_then_pause(worker, 20, 23)
            await _wait_for(lambda: recorder.decisions())
            await asyncio.sleep(0.05)
        finally:
            await worker.stop()
        return recorder, transcribed

    recorder, transcribed = asyncio.run(scenario())
    [decision] = recorder.decisions()
    assert (decision["start_chunk_idx"], decision["end_chunk_idx"]) == (19, 23)
    assert transcribed == [AUDIO[19 * SLOT:24 * SLOT]]
    assert recorder.counts["asr_fallback_skipped"] == 1
    assert "asr_fallback_invocations" not in recorder.counts


def test_worker_idle_mode_transcribes_when_idle(monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", "idle")

    async def scenario():
        recorder, transcribed = _Recorder(), []
        worker = _fallback_worker(recorder, transcribed)
        worker.start()
        try:
            await _calm_utterance_then_pause(worker)
            await _wait_for(lambda: recorder.decisions())
        finally:
            await worker.stop()
        return recorder

    recorder = asyncio.run(scenario())
    assert [d["action"] for d in recorder.decisions()] == ["mask"]
    assert recorder.counts["asr_fallback_invocations"] == 1
