"""
Utterance-aware ASR windows (services/inference_worker.py).

Byte offsets use the shell's 250 ms slots: slot ``s`` holds bytes
``[s * SLOT, (s + 1) * SLOT)``, and a 500 ms chunk ending at slot ``e`` covers
slots ``(e - 1, e)``, as the AudioChunker produces them.
"""

from __future__ import annotations

import asyncio
import time
from typing import Optional

import pytest

from config.settings import settings
from services.inference_worker import (
    AsrDebouncer,
    InferenceJob,
    SessionInferenceWorker,
    UtteranceSegmenter,
    asr_context_seconds,
    build_segmenter,
    run_asr_request,
    run_inference_job,
)
from pipeline.asr_service import ASRResult, MockASRService
from pipeline.moderation_pipeline import ModerationPipeline, asr_window_range
from pipeline.ser_service import MockSERInference, SERResult
from pipeline.toxicity_service import MockToxicityInference, ToxicityResult

SLOT = settings.SAMPLE_RATE * settings.bytes_per_sample // 4  # 250 ms = 8 000 B
WINDOW = 16 * SLOT  # 4 s of context per job


def _session_audio(slots: int = 64) -> bytes:
    """Audio whose every slot is distinguishable (slot s filled with byte s)."""
    return b"".join(bytes([s % 251]) * SLOT for s in range(slots))


AUDIO = _session_audio()


def _job(end_slot: int, speech: bool = True) -> InferenceJob:
    end_byte = (end_slot + 1) * SLOT
    window_start = max(0, end_byte - WINDOW)
    return InferenceJob(
        chunk_id=f"c{end_slot}",
        chunk_index=end_slot - 1,
        pcm=AUDIO[end_byte - 2 * SLOT:end_byte] if speech else b"",
        start_ms=(end_slot - 1) * 250.0,
        end_ms=(end_slot + 1) * 250.0,
        end_byte=end_byte,
        window=AUDIO[window_start:end_byte] if speech else b"",
        window_start_byte=window_start if speech else end_byte,
        enqueued_at=time.monotonic(),
        start_chunk_idx=end_slot - 1,
        end_chunk_idx=end_slot,
        is_speech=speech,
    )


def _ser(triggered: bool, confidence: Optional[float] = None) -> SERResult:
    return SERResult(
        emotion="angry" if triggered else "neutral",
        confidence=confidence if confidence is not None else (0.9 if triggered else 0.1),
        triggered=triggered,
        latency_ms=1.0,
    )


def _segmenter(end_silence_slots=2, max_slots=16, overlap_slots=2) -> UtteranceSegmenter:
    return UtteranceSegmenter(end_silence_slots * SLOT, max_slots * SLOT, overlap_slots * SLOT)


def _range(request) -> tuple[int, int]:
    """Decision range the pipeline derives for a request (moderation_pipeline contract)."""
    return asr_window_range(request.job.start_chunk_idx, request.job.end_chunk_idx, len(request.audio))


# ── UtteranceSegmenter ─────────────────────────────────────────────────────────

def test_utterance_is_transcribed_once_when_silence_ends_it():
    seg = _segmenter()
    # Speech chunks (0,1) … (5,6); only (2,3) sounds angry.
    for end in range(1, 7):
        assert seg.on_speech(_job(end), _ser(end == 3)) is None
    assert seg.pending
    # One non-speech slot (250 ms) is a pause between words, not an utterance end.
    assert seg.on_silence(_job(7, speech=False).end_byte) is None
    request = seg.on_silence(_job(8, speech=False).end_byte)

    assert request is not None and request.reason == "utterance_end"
    assert request.audio == AUDIO[0:7 * SLOT]  # whole utterance, slots 0..6
    assert request.start_byte == 0
    assert request.job.chunk_id == "c6"
    assert _range(request) == (0, 6)
    assert request.event_job.start_ms == 0.0 and request.event_job.end_ms == 1750.0
    assert not seg.pending
    assert seg.on_silence(_job(9, speech=False).end_byte) is None


def test_untriggered_utterance_never_reaches_asr():
    seg = _segmenter()
    for end in range(1, 7):
        assert seg.on_speech(_job(end), _ser(False)) is None
    assert not seg.pending
    assert seg.on_silence(_job(8, speech=False).end_byte) is None
    assert seg.flush() is None


def test_next_utterance_starts_at_its_own_first_chunk():
    seg = _segmenter()
    seg.on_speech(_job(1), _ser(True))
    assert seg.on_silence(_job(3, speech=False).end_byte) is not None
    for end in range(10, 13):
        seg.on_speech(_job(end), _ser(end == 12))
    request = seg.on_silence(_job(14, speech=False).end_byte)
    assert request.audio == AUDIO[9 * SLOT:13 * SLOT]
    assert _range(request) == (9, 12)


def test_long_utterance_is_cut_at_max_length_with_overlap():
    seg = _segmenter(max_slots=16, overlap_slots=2)
    requests = []
    for end in range(1, 25):
        request = seg.on_speech(_job(end), _ser(end in (5, 20)))
        if request is not None:
            requests.append(request)
    assert [r.reason for r in requests] == ["max_length"]
    first = requests[0]
    assert first.audio == AUDIO[0:16 * SLOT]  # exactly the 4 s maximum
    assert _range(first) == (0, 15)

    requests.append(seg.on_silence(_job(26, speech=False).end_byte))
    second = requests[1]
    assert second.reason == "utterance_end"
    # Continues 2 slots (500 ms) before the cut, so words on the cut are heard whole.
    assert second.start_byte == 14 * SLOT
    assert second.audio == AUDIO[14 * SLOT:25 * SLOT]
    assert _range(second) == (14, 24)
    assert all(len(r.audio) <= 16 * SLOT for r in requests)


def test_untriggered_continuation_after_a_cut_is_not_transcribed():
    seg = _segmenter(max_slots=8)
    cuts = [seg.on_speech(_job(end), _ser(end == 2)) for end in range(1, 13)]
    assert [c.reason for c in cuts if c is not None] == ["max_length"]
    assert seg.on_silence(_job(14, speech=False).end_byte) is None


def test_flush_transcribes_a_pending_utterance():
    seg = _segmenter()
    assert seg.flush() is None
    for end in range(1, 4):
        seg.on_speech(_job(end), _ser(True))
    request = seg.flush()
    assert request.reason == "flush"
    assert request.audio == AUDIO[0:4 * SLOT]
    assert seg.flush() is None


def test_strongest_triggered_emotion_is_kept():
    seg = _segmenter()
    seg.on_speech(_job(1), _ser(True, 0.7))
    seg.on_speech(_job(2), _ser(True, 0.95))
    seg.on_speech(_job(3), _ser(True, 0.8))
    assert seg.flush().ser_result.confidence == 0.95


def test_window_shorter_than_utterance_is_clamped_and_range_follows_audio():
    seg = _segmenter(max_slots=40)
    for end in range(1, 25):
        seg.on_speech(_job(end), _ser(True))
    request = seg.flush()
    # Each job only carries 4 s of context: the request holds what exists.
    assert len(request.audio) == WINDOW
    assert request.start_byte == 25 * SLOT - WINDOW
    assert _range(request) == (9, 24)


# ── Legacy debouncer through the same interface ────────────────────────────────

def test_debouncer_keeps_legacy_windows():
    seg = AsrDebouncer(min_new_bytes=4 * SLOT)
    assert seg.end_silence_bytes is None and not seg.pending
    out = [seg.on_speech(_job(end), _ser(end >= 3)) for end in range(1, 12)]
    windows = [(r.start_byte // SLOT, r.job.end_chunk_idx) for r in out if r is not None]
    assert windows == [(0, 3), (4, 7), (8, 11)]
    assert seg.on_silence(_job(14, speech=False).end_byte) is None
    assert seg.flush() is None


def test_build_segmenter_follows_settings(monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "utterance")
    monkeypatch.setattr(settings, "PIPELINE_UTTERANCE_MAX_SECONDS", 6.0)
    assert isinstance(build_segmenter(), UtteranceSegmenter)
    assert asr_context_seconds() == 6.0
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "debounce")
    assert isinstance(build_segmenter(), AsrDebouncer)
    assert asr_context_seconds() == settings.PIPELINE_ASR_WINDOW_SECONDS
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "sentences")
    with pytest.raises(ValueError):
        build_segmenter()


# ── Worker: silence markers, idle flush, emitted ranges ────────────────────────

class _Recorder:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.counts: dict[str, int] = {}

    async def send(self, message: dict) -> None:
        self.sent.append(message)

    async def persist(self, _decision) -> int:
        return 1

    def count(self, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1

    def decisions(self) -> list[dict]:
        return [m for m in self.sent if m["type"] == "chunk_decision"]


def _worker(recorder: _Recorder, transcribed: list, idle_flush_s: float = 5.0) -> SessionInferenceWorker:
    class RecordingASR(MockASRService):
        async def transcribe(self, pcm_bytes, sample_rate):
            transcribed.append(pcm_bytes)
            return await super().transcribe(pcm_bytes, sample_rate)

    class SlotSER:
        async def predict(self, pcm_bytes, sample_rate, trigger_threshold=0.6):
            # Slot bytes encode the slot number: slots 3 and 4 are "angry".
            return _ser(pcm_bytes[-1] in (3, 4))

    pipeline = ModerationPipeline(
        ser=SlotSER(),
        asr=RecordingASR(forced_transcript="you are worthless", simulated_latency_ms=1.0),
        toxicity=MockToxicityInference(forced_label="toxic", forced_confidence=0.97, simulated_latency_ms=1.0),
    )
    return SessionInferenceWorker(
        session_id="seg_worker",
        pipeline=pipeline,
        send=recorder.send,
        persist=recorder.persist,
        count=recorder.count,
        queue_size=64,
        stale_after_s=120.0,
        sample_rate=settings.SAMPLE_RATE,
        segmenter=_segmenter(),
        idle_flush_s=idle_flush_s,
    )


async def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "worker did not get there in time"
        await asyncio.sleep(0.01)


def test_worker_emits_one_decision_per_utterance():
    async def scenario():
        recorder, transcribed = _Recorder(), []
        worker = _worker(recorder, transcribed)
        worker.start()
        try:
            for end in range(1, 9):  # speech slots 0..8
                worker.submit(_job(end))
            for end in range(9, 14):  # 1.25 s of silence: one marker is enough
                worker.submit_silence(_job(end, speech=False))
            await _wait_for(lambda: recorder.decisions())
            await asyncio.sleep(0.05)
        finally:
            await worker.stop()
        return recorder, transcribed

    recorder, transcribed = asyncio.run(scenario())
    [decision] = recorder.decisions()
    assert (decision["start_chunk_idx"], decision["end_chunk_idx"]) == (0, 8)
    assert decision["action"] == "mute"
    assert transcribed == [AUDIO[0:9 * SLOT]]
    assert recorder.counts["asr_invocations"] == 1
    assert recorder.counts["ser_invocations"] == 8
    assert recorder.counts["asr_debounced"] == 2  # slots 3 and 4 triggered, deferred to the utterance end
    [event] = [m for m in recorder.sent if m["type"] == "moderation_event"]
    assert event["payload"]["startSec"] == 0.0 and event["payload"]["endSec"] == 2.25


def test_worker_flushes_utterance_when_stream_stops():
    async def scenario():
        recorder, transcribed = _Recorder(), []
        worker = _worker(recorder, transcribed, idle_flush_s=0.1)
        worker.start()
        try:
            for end in range(1, 6):
                worker.submit(_job(end))
            await _wait_for(lambda: recorder.decisions())
        finally:
            await worker.stop()
        return recorder, transcribed

    recorder, transcribed = asyncio.run(scenario())
    [decision] = recorder.decisions()
    assert (decision["start_chunk_idx"], decision["end_chunk_idx"]) == (0, 5)
    assert transcribed == [AUDIO[0:6 * SLOT]]


def test_submit_silence_enqueues_one_marker_per_pause():
    recorder = _Recorder()
    worker = _worker(recorder, [])  # not started: inspect the queue
    worker.submit_silence(_job(3, speech=False))  # no speech yet → nothing to end
    assert worker._queue.qsize() == 0
    worker.submit(_job(1))
    worker.submit_silence(_job(2, speech=False))  # 250 ms: too short
    worker.submit_silence(_job(3, speech=False))  # 500 ms: ends the utterance
    worker.submit_silence(_job(4, speech=False))
    queued = [worker._queue.get_nowait() for _ in range(worker._queue.qsize())]
    assert [(j.chunk_id, j.is_speech) for j in queued] == [("c1", True), ("c3", False)]


def test_debounce_worker_sends_no_silence_markers():
    recorder = _Recorder()
    worker = _worker(recorder, [])
    worker._segmenter = AsrDebouncer(4 * SLOT)
    worker.submit(_job(1))
    worker.submit_silence(_job(5, speech=False))
    assert worker._queue.qsize() == 1


# ── Regression: fragmented windows produced false mutes (CREMA-D, 2026-10-09) ──
#
# On clean CREMA-D sentences the legacy debounced windows transcribed partial
# audio into toxic-sounding fragments (whole-clip Whisper was correct each
# time) and the clips were muted.  The fake ASR below returns the live
# fragment for any window that is not the whole sentence; utterance windows
# must only ever transcribe the whole sentence.

CREMA_FALSE_MUTES = [
    ("I wonder what this is about", ["I wonder what the fuck"]),
    ("The airplane is almost full", ["The Airplayers", "Those fools"]),
    ("The airplane is almost full", ["The airplane is up.", "almost bull"]),
    ("I would like a new alarm clock", ["I was... like a new alarm.", "Fuck."]),
]
_PROFANE = ("fuck", "fools", "bull")


class _FragmentingASR(MockASRService):
    """Whole sentence for a window spanning it, else the next live fragment."""

    def __init__(self, sentence: str, fragments: list[str], sentence_bytes: int) -> None:
        super().__init__(simulated_latency_ms=0.0)
        self._sentence, self._fragments, self._bytes = sentence, list(fragments), sentence_bytes
        self.windows: list[int] = []

    async def transcribe(self, pcm_bytes, sample_rate):
        self.windows.append(len(pcm_bytes))
        text = self._sentence if len(pcm_bytes) >= self._bytes else (self._fragments.pop(0) if self._fragments else "")
        return ASRResult(transcript=text, latency_ms=1.0)


class _KeywordToxicity(MockToxicityInference):
    async def classify(self, text):
        hit = any(word in text.lower() for word in _PROFANE)
        return ToxicityResult(label="toxic" if hit else "safe", confidence=0.97, latency_ms=1.0)


def _moderate_sentence(segmenter, sentence: str, fragments: list[str]) -> tuple[list[str], list[int]]:
    """Stream a 2.75 s sentence (speech slots 0..10, SER triggered throughout) then silence."""
    asr = _FragmentingASR(sentence, fragments, sentence_bytes=11 * SLOT)
    pipeline = ModerationPipeline(
        ser=MockSERInference(forced_emotion="angry", forced_confidence=0.9, simulated_latency_ms=0.0),
        asr=asr,
        toxicity=_KeywordToxicity(),
    )

    async def run() -> list[str]:
        actions = []
        for end in range(1, 11):
            _, decision, _ = await run_inference_job(pipeline, "crema", _job(end), segmenter, settings.SAMPLE_RATE)
            if decision is not None:
                actions.append(decision.action)
        request = segmenter.on_silence(_job(13, speech=False).end_byte) or segmenter.flush()
        if request is not None:
            actions.append((await run_asr_request(pipeline, "crema", request, settings.SAMPLE_RATE)).action)
        return actions

    return asyncio.run(run()), asr.windows


@pytest.mark.parametrize("sentence,fragments", CREMA_FALSE_MUTES)
def test_utterance_windows_transcribe_clean_sentence_whole(sentence, fragments):
    actions, windows = _moderate_sentence(_segmenter(), sentence, fragments)
    assert windows == [11 * SLOT]          # one ASR call on the whole sentence
    assert actions == ["warn"]             # SER-only warn, never a mute


@pytest.mark.parametrize("sentence,fragments", CREMA_FALSE_MUTES)
def test_debounce_windows_reproduce_the_false_mute(sentence, fragments):
    actions, _ = _moderate_sentence(AsrDebouncer(4 * SLOT), sentence, fragments)
    assert "mute" in actions
