"""
tests/test_ws_disconnect.py
───────────────────────────
Regression test for the /ws/audio shutdown race: a client that disconnects
while its SessionInferenceWorker is mid-job (persisting a decision through
aiosqlite, or sending) must never leave the endpoint hanging in
``worker.stop()``, and must never leave a decision row without its audit entry.

The client deliberately does NOT drain the worker before disconnecting.  Every
speech chunk triggers a full decision (ASR debounce disabled) and each decision
transaction is held open for PERSIST_DELAY_S between the decision row and its
audit entry; the disconnect is swept across that window, so most rounds close
the socket while the worker is inside ``_persist_decision``.

Starlette's TestClient cancels the endpoint task right after sending the
disconnect, so the endpoint's cleanup runs under cancellation, as it can in
production.  Before the fix that cancellation cut the decision transaction
mid-flush, leaving the SQLite write lock held: the next session's writes failed
with "database is locked" (or hung, without a busy timeout).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import struct
import threading
import time
import uuid
from pathlib import Path

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from config.settings import settings
from app.main import app
from services.session_manager import session_manager
from models import crud as db_crud
from pipeline import factory
from pipeline.asr_service import MockASRService
from pipeline.moderation_pipeline import ModerationPipeline
from pipeline.ser_service import MockSERInference
from pipeline.toxicity_service import MockToxicityInference

SR = 16_000
BYTES_PER_SECOND = SR * 2
FRAME = BYTES_PER_SECOND // 4
ROUNDS = 24
ROUND_TIMEOUT_S = 15.0
PERSIST_DELAY_S = 0.02


@pytest.fixture
def triggering_runtime(monkeypatch):
    """Mock runtime in which every speech chunk yields a persisted decision."""
    pipeline = ModerationPipeline(
        ser=MockSERInference(forced_emotion="angry", forced_confidence=0.95, simulated_latency_ms=1.0),
        asr=MockASRService(forced_transcript="you are worthless", simulated_latency_ms=1.0),
        toxicity=MockToxicityInference(forced_label="toxic", forced_confidence=0.97, simulated_latency_ms=1.0),
    )
    runtime = factory.PipelineRuntime(
        mode="mock",
        models={
            stage: factory.ModelStatus(loaded=True, implementation="mock", mock=True)
            for stage in ("ser", "asr", "toxicity")
        },
        pipeline=pipeline,
    )
    monkeypatch.setattr(settings, "PIPELINE_INFERENCE_QUEUE_SIZE", 64)
    monkeypatch.setattr(settings, "PIPELINE_STALE_CHUNK_SECONDS", 120.0)
    monkeypatch.setattr(settings, "PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS", 0.0)
    monkeypatch.setattr(settings, "VAD_ENGINE", "energy")
    monkeypatch.setattr(settings, "VAD_ENERGY_ADAPTIVE", False)

    # Hold each decision transaction open between the decision row and its
    # audit entry, so the client's disconnect lands mid-persist.
    original_audit = db_crud.create_audit_entry

    async def slow_audit_entry(db, *args, **kwargs):
        if kwargs.get("event_type") == "moderation_decision":
            await asyncio.sleep(PERSIST_DELAY_S)
        return await original_audit(db, *args, **kwargs)

    monkeypatch.setattr(db_crud, "create_audit_entry", slow_audit_entry)

    previous = factory._runtime
    factory.set_pipeline_runtime(runtime)
    yield runtime
    factory.set_pipeline_runtime(previous)


async def _receive_with_timeout(stream, timeout: float):
    with anyio.fail_after(timeout):
        return await stream.receive()


def _receive_json(ws, timeout: float = 10.0) -> dict:
    """receive_json() that fails instead of hanging when nothing arrives."""
    message = ws.portal.call(_receive_with_timeout, ws._send_rx, timeout)
    ws._raise_on_close(message)
    return json.loads(message["text"])


def _loud_pcm(seconds: float, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    wave = np.clip(rng.standard_normal(int(seconds * SR)) * 0.3, -1.0, 1.0)
    return (wave * 32767).astype(np.int16).tobytes()


def _stream_and_disconnect(session_id: str, token: str, pcm: bytes, linger_s: float) -> None:
    """Stream audio, then leave the socket ``linger_s`` after the first moderation_event."""
    client = TestClient(app)
    with client.websocket_connect(f"/ws/audio/{session_id}?token={token}") as ws:
        assert _receive_json(ws)["type"] == "connection_established"
        for i in range(0, len(pcm), FRAME):
            ws.send_bytes(struct.pack("<I", i // FRAME) + pcm[i:i + FRAME])
        while True:
            message = _receive_json(ws)
            assert message["type"] != "error", message
            if message["type"] == "moderation_event":
                break
        time.sleep(linger_s)
    # Leaving the block closes the socket and waits for the endpoint to return.


def _run_bounded(target, *args) -> None:
    """Run ``target`` in a thread and fail (instead of hanging) if it overruns."""
    errors: list[BaseException] = []

    def runner() -> None:
        try:
            target(*args)
        except BaseException as exc:  # noqa: BLE001 — re-raised below
            errors.append(exc)

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join(ROUND_TIMEOUT_S)
    assert not thread.is_alive(), (
        f"/ws/audio endpoint did not finish within {ROUND_TIMEOUT_S}s of the client disconnecting"
    )
    if errors:
        raise errors[0]


def _db_path() -> Path:
    return Path(settings.async_database_url.split("///", 1)[1])


@pytest.mark.timeout(ROUNDS * ROUND_TIMEOUT_S + 30)
def test_disconnect_mid_inference_does_not_hang(triggering_runtime, ws_token, caplog):
    pcm = _loud_pcm(4.0, seed=7)
    session_ids = [f"disconnect_race_{uuid.uuid4().hex[:8]}" for _ in range(ROUNDS)]

    for i, session_id in enumerate(session_ids):
        # Sweep the disconnect across the next job's SER → persist → send phases.
        linger_s = (i % 8) * PERSIST_DELAY_S / 4
        _run_bounded(_stream_and_disconnect, session_id, ws_token, pcm, linger_s)
        live = session_manager.get_session(session_id)
        assert live is None or not live.is_active, "endpoint did not clean up the live session"

    # A transaction cut by cancellation shows up as "database is locked" /
    # "no active connection" on the following session's writes.
    db_errors = [r.getMessage() for r in caplog.records
                 if r.levelname == "ERROR" and ("persist" in r.getMessage() or "session record" in r.getMessage())]
    assert not db_errors, db_errors

    # Every persisted decision has its audit entry: no half-written pairs.
    with sqlite3.connect(_db_path()) as conn:
        for session_id in session_ids:
            decisions = conn.execute(
                "SELECT id FROM decisions WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
            audited = conn.execute(
                "SELECT decision_id FROM audit_log WHERE session_id = ? "
                "AND event_type = 'moderation_decision' ORDER BY decision_id",
                (session_id,),
            ).fetchall()
            assert decisions, f"{session_id}: the first decision was emitted but not persisted"
            assert decisions == audited, f"{session_id}: decision/audit rows out of step"
