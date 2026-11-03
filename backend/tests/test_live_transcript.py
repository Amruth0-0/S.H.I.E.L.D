"""
Live transcript mode (D22): ``transcript`` messages, ``PIPELINE_TRANSCRIBE_ALL``
and ``PERSIST_CLEAN_TRANSCRIPTS``.

Every transcribed window is sent as a ``transcript`` message, clean ones
included; ``chunk_decision`` / ``moderation_event`` are unchanged.  Worker
helpers are shared with ``test_asr_fallback``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from config.settings import settings
from services.inference_worker import admit_request, build_segmenter, build_transcript_message, should_persist
from services.session_manager import SessionStats
from pipeline.factory import engine_config
from config.pipeline_config import PipelineConfig
from tests.test_asr_fallback import _calm, _calm_utterance_then_pause, _fallback_worker, _request
from tests.test_asr_segmentation import _job, _Recorder, _wait_for


def _decision(action="allow", transcript="see you at eight", label="safe", confidence=0.95):
    return SimpleNamespace(
        session_id="s1", timestamp=1_700_000_000.0, transcript=transcript, action=action,
        toxicity_label=label, toxicity_confidence=confidence, start_chunk_idx=0, end_chunk_idx=6,
    )


def _transcripts(recorder: _Recorder) -> list[dict]:
    return [m["payload"] for m in recorder.sent if m["type"] == "transcript"]


# ── Settings ───────────────────────────────────────────────────────────────────

def test_transcribe_all_defaults_off_and_implies_always(monkeypatch):
    fields = type(settings).model_fields
    assert fields["PIPELINE_TRANSCRIBE_ALL"].default is False
    assert fields["PERSIST_CLEAN_TRANSCRIPTS"].default is False
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", "off")
    assert settings.asr_fallback_mode == "off"
    monkeypatch.setattr(settings, "PIPELINE_TRANSCRIBE_ALL", True)
    assert settings.asr_fallback_mode == "always"


def test_transcribe_all_turns_the_fallback_on(monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "utterance")
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", "off")
    monkeypatch.setattr(settings, "PIPELINE_TRANSCRIBE_ALL", True)
    seg = build_segmenter()
    seg.on_speech(_job(1), _calm(0.1))
    assert seg.flush() is not None


@pytest.mark.parametrize("fallback", ["off", "idle"])
def test_transcribe_all_admits_even_when_busy(monkeypatch, fallback):
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", fallback)
    monkeypatch.setattr(settings, "PIPELINE_TRANSCRIBE_ALL", True)
    request = _request(True)
    counts: list[str] = []
    assert admit_request(request, SimpleNamespace(asr_busy=True), counts.append, queue_empty=False) is request
    assert counts == ["utterances"]


def test_health_reports_effective_fallback(monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_TRANSCRIBE_ALL", True)
    config = engine_config(settings, PipelineConfig())
    assert config["asr_fallback"] == "always" and config["transcribe_all"] is True


def test_session_stats_has_coverage_counters():
    stats = SessionStats(session_id="s")
    assert stats.utterances == 0 and stats.transcripts_emitted == 0


# ── Message ────────────────────────────────────────────────────────────────────

def test_transcript_message_shape():
    message = build_transcript_message(_decision(), _request(True), event_id=None, persisted=False)
    payload = message["payload"]
    assert message["type"] == "transcript"
    assert payload["text"] == "see you at eight"
    assert (payload["action"], payload["severity"]) == ("allow", "safe")
    assert payload["toxicityScore"] == pytest.approx(0.05)
    assert (payload["startChunkIdx"], payload["endChunkIdx"]) == (0, 6)
    assert payload["eventId"] is None and payload["persisted"] is False and payload["untriggered"] is True
    assert payload["id"] == "s1:0"
    assert payload["timestamp"].startswith("2023-11-14T22:13:20")


def test_transcript_message_skips_empty_clean_windows_only():
    assert build_transcript_message(_decision(transcript="  "), _request(True)) is None
    warn = build_transcript_message(_decision(action="warn", transcript=""), _request(False))
    assert warn["payload"]["action"] == "warn" and warn["payload"]["text"] == ""
    review = build_transcript_message(_decision(action="flag_for_review"), _request(False))
    assert (review["payload"]["action"], review["payload"]["severity"]) == ("flag", "flag")


def test_should_persist_clean_only_when_opted_in(monkeypatch):
    allow, mask = _decision(), _decision(action="mask")
    assert should_persist(mask, _request(True)) and should_persist(allow, _request(False))
    assert not should_persist(allow, _request(True))
    monkeypatch.setattr(settings, "PERSIST_CLEAN_TRANSCRIPTS", True)
    assert should_persist(allow, _request(True))


# ── Worker ─────────────────────────────────────────────────────────────────────

class _PersistRecorder(_Recorder):
    def __init__(self) -> None:
        super().__init__()
        self.persisted: list = []

    async def persist(self, decision) -> int:
        self.persisted.append(decision)
        return 41 + len(self.persisted)


def _run_calm(monkeypatch, label, confidence):
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", "off")
    monkeypatch.setattr(settings, "PIPELINE_TRANSCRIBE_ALL", True)

    async def scenario():
        recorder, transcribed = _PersistRecorder(), []
        worker = _fallback_worker(recorder, transcribed, label=label, confidence=confidence)
        worker.start()
        try:
            await _calm_utterance_then_pause(worker)
            await _wait_for(lambda: _transcripts(recorder))
        finally:
            await worker.stop()
        return recorder

    return asyncio.run(scenario())


def test_worker_sends_clean_transcript_without_persisting(monkeypatch):
    recorder = _run_calm(monkeypatch, "safe", 0.95)
    [line] = _transcripts(recorder)
    assert line["text"] == "you are worthless" and line["action"] == "allow"
    assert line["persisted"] is False and line["eventId"] is None
    assert recorder.decisions() == [] and recorder.persisted == []
    assert not [m for m in recorder.sent if m["type"] == "moderation_event"]
    assert recorder.counts["transcripts_emitted"] == 1 and recorder.counts["utterances"] == 1


def test_worker_persists_clean_transcript_when_opted_in(monkeypatch):
    monkeypatch.setattr(settings, "PERSIST_CLEAN_TRANSCRIPTS", True)
    recorder = _run_calm(monkeypatch, "safe", 0.95)
    [line] = _transcripts(recorder)
    assert line["persisted"] is True and line["eventId"] is None
    assert len(recorder.persisted) == 1 and recorder.decisions() == []


def test_worker_flagged_transcript_links_moderation_event(monkeypatch):
    recorder = _run_calm(monkeypatch, "toxic", 0.80)
    types = [m["type"] for m in recorder.sent if m["type"] != "processing_status"]
    assert types == ["chunk_decision", "moderation_event", "transcript"]
    event = next(m["payload"] for m in recorder.sent if m["type"] == "moderation_event")
    [line] = _transcripts(recorder)
    assert line["action"] == "mask" and line["eventId"] == event["id"] == "42"
    assert line["persisted"] is True
    [decision] = recorder.decisions()
    assert (decision["start_chunk_idx"], decision["end_chunk_idx"]) == (line["startChunkIdx"], line["endChunkIdx"])
