"""
Cross-layer index contract (backend half).

Streams seq-tagged 250 ms frames through the real ``/ws/audio`` endpoint the
way the native shell does — ``[uint32 LE seq][PCM]``, seq 0-based and never
rewound — and asserts that every decision's inclusive
``[start_chunk_idx, end_chunk_idx]`` names exactly the shell slots holding
the offending audio, across a WebSocket reconnect and an upstream seq gap.

Decisions arrive asynchronously from the per-session inference worker as
``chunk_decision`` messages; ``chunk_processed`` only acknowledges each
window's own seq range.  With ASR debouncing, the first triggered window
yields the decision and its range is extended back over the ASR window, so the
invariant checked is: the mute range contains the offending slot, ends at the
triggering window's last slot, and uses absolute (never rewound) seqs.

The shell half (the slot named here is the slot silenced) is
``frontend/src-tauri/tests/test_index_contract.rs``.
"""

from __future__ import annotations

import json
import struct

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

import controllers.websocket as ws_module
from config.settings import settings
from app.main import app
from pipeline import factory
from pipeline.decision_engine import DecisionEngine
from pipeline.moderation_pipeline import ModerationPipeline
from config.pipeline_config import PipelineConfig
from pipeline.ser_service import SERInference, SERResult
from pipeline.asr_service import MockASRService
from pipeline.toxicity_service import MockToxicityInference

FRAME_SAMPLES = settings.SAMPLE_RATE // 4  # 250 ms
QUIET, LOUD = 4000, 30000


class AmplitudeSER(SERInference):
    """Triggers (angry) only on chunks containing the loud offending frame."""

    async def predict(self, pcm_bytes, sample_rate, trigger_threshold=0.60):
        peak = int(np.abs(np.frombuffer(pcm_bytes, dtype=np.int16)).max())
        hit = peak > (QUIET + LOUD) // 2
        return SERResult(
            emotion="angry" if hit else "neutral",
            confidence=0.95 if hit else 0.10,
            triggered=hit,
            latency_ms=0.0,
        )


def _frame(seq: int, offending: bool) -> bytes:
    t = np.arange(FRAME_SAMPLES) / settings.SAMPLE_RATE
    amp = LOUD if offending else QUIET
    pcm = (np.sin(2 * np.pi * 440 * t) * amp).astype(np.int16).tobytes()
    return struct.pack("<I", seq) + pcm


def _drain(ws, idle_s: float = 1.0) -> list[dict]:
    """Receive JSON messages until none arrives for ``idle_s`` seconds."""

    async def _recv(stream):
        with anyio.fail_after(idle_s):
            return await stream.receive()

    out = []
    while True:
        try:
            message = ws.portal.call(_recv, ws._send_rx)
        except TimeoutError:
            return out
        ws._raise_on_close(message)
        out.append(json.loads(message["text"]))


def _stream(client: TestClient, token: str, session_id: str, seqs, offending: int) -> list[dict]:
    """Send frames for ``seqs`` and collect every message the session emits."""
    url = f"/ws/audio/{session_id}?token={token}"
    with client.websocket_connect(url) as ws:
        assert ws.receive_json()["type"] == "connection_established"
        for seq in seqs:
            ws.send_bytes(_frame(seq, seq == offending))
        return _drain(ws)


@pytest.fixture
def client(monkeypatch):
    # The range assertions below pin the legacy debounce windows; utterance
    # windows are covered by test_utterance_range_covers_whole_utterance.
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "debounce")
    pipeline = ModerationPipeline(
        ser=AmplitudeSER(),
        asr=MockASRService(forced_transcript="you're dead"),
        toxicity=MockToxicityInference(forced_label="threat", forced_confidence=0.95),
        engine=DecisionEngine(),
        # AmplitudeSER fires on the offending slot itself; pin SER to the 0.5 s
        # chunk so only the chunks containing that slot trigger.
        config=PipelineConfig(ser_window_seconds=0.5),
    )
    previous = factory._runtime
    runtime = factory.build_mock_runtime()
    runtime.pipeline = pipeline
    factory.set_pipeline_runtime(runtime)
    yield TestClient(app)
    factory.set_pipeline_runtime(previous)


def _windows(msgs):
    return [
        (m["start_chunk_idx"], m["end_chunk_idx"])
        for m in msgs
        if m["type"] == "chunk_processed"
    ]


def _muted(msgs):
    return [
        (m["start_chunk_idx"], m["end_chunk_idx"])
        for m in msgs
        if m["type"] == "chunk_decision" and m["action"] == "mute"
    ]


def test_decisions_name_offending_slot_across_reconnect(client, ws_token):
    # Session 1: shell seqs 0..7, offending audio captured in slot 3.
    first = _stream(client, ws_token, "idx_contract_a", range(0, 8), offending=3)
    assert _windows(first) == [(s, s + 1) for s in range(0, 7)]
    # Window (2, 3) triggers; its ASR window covers slots 0..3.
    assert _muted(first) == [(0, 3)]

    # WS reconnect: the shell keeps counting — the new backend session must
    # use the absolute seqs from the header, not restart at 0.
    second = _stream(client, ws_token, "idx_contract_b", range(8, 16), offending=12)
    assert _windows(second) == [(s, s + 1) for s in range(8, 15)]
    assert _muted(second) == [(8, 12)]


def test_utterance_range_covers_whole_utterance(client, monkeypatch, ws_token):
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "utterance")
    url = f"/ws/audio/idx_contract_utt?token={ws_token}"
    with client.websocket_connect(url) as ws:
        assert ws.receive_json()["type"] == "connection_established"
        # Speech in slots 40..47 (offending slot 43), then 1 s of silence.
        for seq in range(40, 48):
            ws.send_bytes(_frame(seq, seq == 43))
        for seq in range(48, 52):
            ws.send_bytes(struct.pack("<I", seq) + bytes(FRAME_SAMPLES * 2))
        msgs = _drain(ws)
    # One ASR call for the whole utterance; its range is every slot transcribed
    # (chunk (47, 48) is half speech, so VAD counts it: the utterance ends at 48).
    assert _muted(msgs) == [(40, 48)]


def test_seq_gap_is_counted_and_not_straddled(client, monkeypatch, ws_token):
    chunkers = []

    class RecordingChunker(ws_module.AudioChunker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            chunkers.append(self)

    monkeypatch.setattr(ws_module, "AudioChunker", RecordingChunker)
    msgs = _stream(client, ws_token, "idx_contract_gap", [20, 21, 22, 25, 26, 27], offending=26)

    assert _windows(msgs) == [(20, 21), (21, 22), (25, 26), (26, 27)]
    [(start, end)] = _muted(msgs)
    assert end == 26 and 20 <= start <= 26
    # Seqs 23 and 24 never arrived: that is what dropped_chunks reports.
    assert chunkers[0].dropped_frames == 2


# ── Non-PCM clients (e.g. a MediaRecorder webm stream) ────────────────────────

# Start of a real MediaRecorder `audio/webm` blob: EBML header ID + size.
WEBM_HEAD = bytes.fromhex("1a45dfa3 9f4286810142f7810142f2810442f381084282847765626d")


def test_webm_stream_is_rejected_not_read_as_seq(client, monkeypatch, ws_token):
    from starlette.websockets import WebSocketDisconnect

    chunkers = []

    class RecordingChunker(ws_module.AudioChunker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            chunkers.append(self)

    monkeypatch.setattr(ws_module, "AudioChunker", RecordingChunker)
    url = f"/ws/audio/idx_contract_webm?token={ws_token}"
    with client.websocket_connect(url) as ws:
        assert ws.receive_json()["type"] == "connection_established"
        ws.send_bytes(WEBM_HEAD + bytes(4000))
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1003
    # Nothing was ingested, so no phantom seq gap / dropped frames.
    assert chunkers[0].dropped_frames == 0
    assert chunkers[0]._expected_seq is None


def test_partial_sample_frame_closes_stream(client, ws_token):
    # A payload that is not whole i16 samples means a broken client: the
    # stream is closed (1003) rather than silently re-aligned.
    from starlette.websockets import WebSocketDisconnect

    url = f"/ws/audio/idx_contract_odd?token={ws_token}"
    with client.websocket_connect(url) as ws:
        assert ws.receive_json()["type"] == "connection_established"
        ws.send_bytes(_frame(0, False))
        ws.send_bytes(struct.pack("<I", 1) + b"\x00\x01\x02")  # not whole i16 samples
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1003
