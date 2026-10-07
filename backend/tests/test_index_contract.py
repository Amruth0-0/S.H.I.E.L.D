"""
Cross-layer index contract (backend half).

Streams seq-tagged 250 ms frames through the real ``/ws/audio`` endpoint the
way the native shell does — ``[uint32 LE seq][PCM]``, seq 0-based and never
rewound — and asserts that every decision's inclusive
``[start_chunk_idx, end_chunk_idx]`` names exactly the shell slots holding
the offending audio, across a WebSocket reconnect and an upstream seq gap.

The shell half (the slot named here is the slot silenced) is
``frontend/src-tauri/tests/test_index_contract.rs``.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.websocket as ws_module
from app.config import settings
from app.main import app
from pipeline.decision_engine import DecisionEngine
from pipeline.moderation_pipeline import ModerationPipeline
from pipeline.pipeline_config import PipelineConfig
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


def _stream(client: TestClient, session_id: str, seqs, offending: int) -> list[dict]:
    """Send frames for ``seqs`` and collect every chunk message."""
    out = []
    url = f"/ws/audio/{session_id}?token={settings.AUTH_SECRET_TOKEN}"
    with client.websocket_connect(url) as ws:
        assert ws.receive_json()["type"] == "connection_established"
        prev = None
        for seq in seqs:
            ws.send_bytes(_frame(seq, seq == offending))
            # One window per frame once two contiguous frames are buffered.
            if prev is not None and seq == prev + 1:
                out.append(ws.receive_json())
            prev = seq
    return out


@pytest.fixture
def client(monkeypatch):
    pipeline = ModerationPipeline(
        ser=AmplitudeSER(),
        asr=MockASRService(forced_transcript="you're dead"),
        toxicity=MockToxicityInference(forced_label="threat", forced_confidence=0.95),
        engine=DecisionEngine(),
        config=PipelineConfig(),
    )
    monkeypatch.setattr(ws_module, "default_pipeline", pipeline)
    monkeypatch.setattr(ws_module, "toxicity_model", None)
    return TestClient(app)


def _muted(msgs):
    return [
        (m["start_chunk_idx"], m["end_chunk_idx"])
        for m in msgs
        if m["type"] == "chunk_processed" and m.get("action") == "mute"
    ]


def test_decisions_name_offending_slot_across_reconnect(client):
    # Session 1: shell seqs 0..7, offending audio captured in slot 3.
    first = _stream(client, "idx_contract_a", range(0, 8), offending=3)
    windows = [(m["start_chunk_idx"], m["end_chunk_idx"]) for m in first]
    assert windows == [(s, s + 1) for s in range(0, 7)]
    assert _muted(first) == [(2, 3), (3, 4)]

    # WS reconnect: the shell keeps counting — the new backend session must
    # use the absolute seqs from the header, not restart at 0.
    second = _stream(client, "idx_contract_b", range(8, 16), offending=12)
    windows = [(m["start_chunk_idx"], m["end_chunk_idx"]) for m in second]
    assert windows == [(s, s + 1) for s in range(8, 15)]
    assert _muted(second) == [(11, 12), (12, 13)]


def test_seq_gap_is_counted_and_not_straddled(client, monkeypatch):
    chunkers = []

    class RecordingChunker(ws_module.AudioChunker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            chunkers.append(self)

    monkeypatch.setattr(ws_module, "AudioChunker", RecordingChunker)
    msgs = _stream(client, "idx_contract_gap", [20, 21, 22, 25, 26, 27], offending=26)

    windows = [(m["start_chunk_idx"], m["end_chunk_idx"]) for m in msgs]
    assert windows == [(20, 21), (21, 22), (25, 26), (26, 27)]
    assert _muted(msgs) == [(25, 26), (26, 27)]
    # Seqs 23 and 24 never arrived: that is what dropped_chunks reports.
    assert chunkers[0].dropped_frames == 2
