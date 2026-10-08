"""
tests/test_live_moderation.py
─────────────────────────────
End-to-end tests for the live WebSocket moderation path:

    synthetic PCM ─► /ws/audio ─► VAD ─► per-session worker ─► SER ─► ASR debounce
                 ─► toxicity ─► decision ─► DB + moderation_event

Real model adapters are used wherever the weights ship with the repo:

- SER: ``RealSERInference`` around the real SER v2 ONNX head, normalisation
  stats and calibrated temperature.  Only the wav2vec2 backbone is replaced by
  a small energy-gated fixture extractor (the backbone is a 360 MB download).
- Toxicity: ``RealToxicityInference`` around the real DistilBERT ONNX model.
- ASR: a recording fixture (Whisper cannot transcribe synthetic noise) that
  returns a fixed abusive transcript and records the windows it receives.

Set ``SHIELD_REAL_MODEL_TESTS=1`` to additionally run a smoke test against the
fully real runtime (wav2vec2 + Whisper downloaded / cached).
"""

from __future__ import annotations

import json
import struct
import os
import sqlite3
import time
from pathlib import Path
from typing import List

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.session_manager import session_manager
from app.vad import vad_detector
from pipeline import factory
from pipeline.asr_service import ASRResult, ASRService
from pipeline.ser_service import RealSERInference
from pipeline.toxicity_service import RealToxicityInference

factory._ensure_shield_models_importable()
from shield_models.inference import EXPORTED_DIR, ModelUnavailableError  # noqa: E402
from shield_models.inference.ser_inference import SERInference as SEREngine  # noqa: E402
from shield_models.inference.toxicity_inference import ToxicityInference as ToxicityEngine  # noqa: E402

SR = 16_000
BYTES_PER_SECOND = SR * 2
TOXIC_TRANSCRIPT = "I hate you, you are worthless garbage."
LOUD_RMS = 0.3
CALM_RMS = 0.05


# ── Fixtures ───────────────────────────────────────────────────────────────────

class EnergyGatedExtractor:
    """Stands in for wav2vec2: loud audio → an 'aggressive' embedding."""

    def __init__(self) -> None:
        self.loud: np.ndarray | None = None
        self.calm: np.ndarray | None = None
        self.calls = 0

    def __call__(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        assert sample_rate == SR
        self.calls += 1
        rms = float(np.sqrt(np.mean(waveform ** 2)))
        return self.loud if rms > 0.1 else self.calm


def _pick_embeddings(engine: SEREngine, extractor: EnergyGatedExtractor) -> None:
    """Search the head's input space for one clearly-triggering and one calm embedding."""
    mean = np.load(EXPORTED_DIR / "ser_w2v_norm_mean.npy").reshape(-1)
    std = np.load(EXPORTED_DIR / "ser_w2v_norm_std.npy").reshape(-1)
    rng = np.random.default_rng(0)
    for _ in range(5000):
        emb = (mean + std * rng.standard_normal(mean.shape[0])).astype(np.float32)
        result = engine.predict_embedding(emb)
        if extractor.loud is None and result["trigger_score"] >= 0.75:
            extractor.loud = emb
        elif extractor.calm is None and result["trigger_score"] < 0.10:
            extractor.calm = emb
        if extractor.loud is not None and extractor.calm is not None:
            return
    pytest.fail("Could not find fixture embeddings for the SER head.")


class RecordingASR(ASRService):
    """Returns a fixed transcript and records every window it is given."""

    def __init__(self) -> None:
        self.windows: List[bytes] = []

    async def transcribe(self, pcm_bytes: bytes, sample_rate: int) -> ASRResult:
        self.windows.append(pcm_bytes)
        return ASRResult(transcript=TOXIC_TRANSCRIPT, latency_ms=1.0)


@pytest.fixture
def live_runtime(monkeypatch):
    """Real-adapter runtime installed as the app's default pipeline."""
    extractor = EnergyGatedExtractor()
    try:
        ser_engine = SEREngine(feature_extractor=extractor)
        tox_engine = ToxicityEngine()
    except ModelUnavailableError as exc:
        pytest.skip(f"Model weights unavailable: {exc}")
    _pick_embeddings(ser_engine, extractor)

    asr = RecordingASR()
    pipeline = factory.build_pipeline(
        RealSERInference(ser_engine),
        asr,
        RealToxicityInference(tox_engine, toxic_threshold=settings.PIPELINE_TOXICITY_THRESHOLD),
        settings,
    )
    runtime = factory.PipelineRuntime(
        mode="real",
        models={
            "ser": factory.ModelStatus(True, "RealSERInference", detail="fixture backbone"),
            "asr": factory.ModelStatus(True, "RecordingASR", detail="fixture"),
            "toxicity": factory.ModelStatus(True, "RealToxicityInference"),
        },
        pipeline=pipeline,
    )

    # Deterministic scheduling: no overflow / stale drops, energy-based VAD.
    monkeypatch.setattr(settings, "PIPELINE_INFERENCE_QUEUE_SIZE", 64)
    monkeypatch.setattr(settings, "PIPELINE_STALE_CHUNK_SECONDS", 120.0)
    monkeypatch.setattr(settings, "PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS", 1.0)
    monkeypatch.setattr(vad_detector, "vad_engine", None)

    previous = factory._runtime
    factory.set_pipeline_runtime(runtime)
    yield runtime, asr, extractor
    factory.set_pipeline_runtime(previous)


def _noise(seconds: float, rms: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.standard_normal(int(seconds * SR)) * rms, -1.0, 1.0)


def _to_pcm(waveform: np.ndarray) -> bytes:
    return (waveform * 32767).astype(np.int16).tobytes()


async def _receive_with_timeout(stream, timeout: float):
    with anyio.fail_after(timeout):
        return await stream.receive()


def _receive_json(ws, timeout: float = 60.0) -> dict:
    """receive_json() that fails instead of hanging when nothing arrives."""
    message = ws.portal.call(_receive_with_timeout, ws._send_rx, timeout)
    ws._raise_on_close(message)
    return json.loads(message["text"])


def _db_path() -> Path:
    return Path(settings.async_database_url.split("///", 1)[1])


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_stream_persists_and_emits_moderation_events(live_runtime, monkeypatch, ws_token):
    runtime, asr, extractor = live_runtime
    recorded = []
    from pipeline.latency_logger import latency_logger
    original_record = latency_logger.record
    monkeypatch.setattr(
        latency_logger, "record", lambda d, chunk_index=0: recorded.append(d) or original_record(d, chunk_index)
    )

    session_id = "live_moderation_it"
    before = session_manager.get_pipeline_counters()

    # 1 s calm speech then 3 s shouting → 15 speech chunks (500 ms / 250 ms step).
    audio = np.concatenate([_noise(1.0, CALM_RMS, 1), _noise(3.0, LOUD_RMS, 2)])
    pcm = _to_pcm(audio)
    frame = BYTES_PER_SECOND // 4

    client = TestClient(app)
    events = []
    decisions = []
    with client.websocket_connect(f"/ws/audio/{session_id}?token={ws_token}") as ws:
        assert _receive_json(ws)["type"] == "connection_established"
        for i in range(0, len(pcm), frame):
            # Wire contract: [uint32 LE shell seq][PCM], seq 0-based per 250 ms frame.
            ws.send_bytes(struct.pack("<I", i // frame) + pcm[i:i + frame])
        while len(events) < 3:
            message = _receive_json(ws)
            assert message["type"] != "error", message
            if message["type"] == "moderation_event":
                events.append(message["payload"])
            elif message["type"] == "chunk_decision":
                decisions.append(message)
        # Pending jobs are discarded on disconnect — let the worker drain first.
        deadline = time.monotonic() + 30
        while session_manager.get_session(session_id).ser_invocations < 15:
            assert time.monotonic() < deadline, "inference worker did not drain"
            time.sleep(0.02)

    # ── Emitted events follow the frontend ModerationEvent contract ────────────
    for event in events:
        assert event["sessionId"] == session_id
        assert event["transcript"] == TOXIC_TRANSCRIPT
        assert event["toxicity"]["label"] == "toxic"
        assert event["toxicity"]["confidence"] > 0.9  # real DistilBERT score
        assert event["emotion"]["emotion"] in ("angry", "disgust", "fear")
        assert event["action"] == "mute"
        assert event["severity"] == "mute"
        assert {"id", "timestamp", "latencyMs", "startSec", "endSec"} <= event.keys()

    # ── Shell intercept feed: backend action names + absolute seq ranges ───────
    # Each chunk_decision precedes its moderation_event; ranges end at the
    # triggering window's last slot (4 slots per second of audio).
    assert [d["action"] for d in decisions] == ["mute", "mute", "mute"]
    assert [d["end_chunk_idx"] for d in decisions] == [4, 8, 12]
    assert all(d["start_chunk_idx"] <= d["end_chunk_idx"] for d in decisions)

    # ── ASR debounce: three non-overlapping windows instead of 12 overlapping ──
    # Triggered chunks end at 1.25 s … 4.0 s; ASR fires once >= 1 s of new audio exists.
    assert [len(w) / BYTES_PER_SECOND for w in asr.windows] == [1.25, 1.0, 1.0]
    assert asr.windows[1] == pcm[int(1.25 * BYTES_PER_SECOND):int(2.25 * BYTES_PER_SECOND)]
    assert [e["endSec"] for e in events] == [1.25, 2.25, 3.25]

    # ── Counters expose compute savings ────────────────────────────────────────
    after = session_manager.get_pipeline_counters()
    delta = {k: after[k] - before[k] for k in ("speech_chunks", "ser_invocations", "asr_invocations",
                                               "asr_debounced", "decisions_emitted")}
    assert delta == {
        "speech_chunks": 15,
        "ser_invocations": 15,
        "asr_invocations": 3,
        "asr_debounced": 9,   # 12 triggered chunks − 3 transcribed
        "decisions_emitted": 3,
    }
    assert extractor.calls == 15

    # Every SER'd chunk produced a latency record (12 fast-path + 3 full).
    assert len(recorded) == 3 + 3
    assert sum(1 for d in recorded if d.action == "allow" and not d.ser_triggered) == 3

    # ── Decisions persisted (decision row + audit entry each) ──────────────────
    with sqlite3.connect(_db_path()) as conn:
        actions = [r[0] for r in conn.execute(
            "SELECT action FROM decisions WHERE session_id = ? ORDER BY id", (session_id,))]
        audits = conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE session_id = ? AND event_type = 'moderation_decision'",
            (session_id,),
        ).fetchone()[0]
    assert actions == ["mute", "mute", "mute"]
    assert audits == 3


def test_websocket_refuses_audio_when_models_unavailable(ws_token):
    runtime = factory.PipelineRuntime(
        mode="real",
        models={
            "ser": factory.ModelStatus(False, "unavailable", error="weights missing"),
            "asr": factory.ModelStatus(True, "WhisperASRService"),
            "toxicity": factory.ModelStatus(True, "RealToxicityInference"),
        },
    )
    previous = factory._runtime
    factory.set_pipeline_runtime(runtime)
    try:
        client = TestClient(app)
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["pipeline"]["models"]["ser"]["loaded"] is False
        assert client.get("/health/ready").status_code == 503

        with client.websocket_connect(f"/ws/audio/refused?token={ws_token}") as ws:
            message = _receive_json(ws, timeout=10)
            assert message["type"] == "error"
            assert message["payload"]["code"] == "models_unavailable"
            assert "weights missing" in message["payload"]["message"]
    finally:
        factory.set_pipeline_runtime(previous)


def test_health_reports_loaded_models(live_runtime):
    client = TestClient(app)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["pipeline"]["mode"] == "real"
    assert body["pipeline"]["ready"] is True
    assert set(body["pipeline"]["models"]) == {"ser", "asr", "toxicity"}
    assert "asr_invocations" in body["counters"]
    assert client.get("/health/ready").status_code == 200


@pytest.mark.skipif(os.getenv("SHIELD_REAL_MODEL_TESTS") != "1", reason="set SHIELD_REAL_MODEL_TESTS=1")
def test_fully_real_runtime_streams(monkeypatch, ws_token):
    """Smoke test with wav2vec2 + Whisper + DistilBERT actually loaded."""
    runtime = factory.build_real_runtime(settings)
    assert runtime.ready, runtime.failure_summary()
    monkeypatch.setattr(vad_detector, "vad_engine", None)
    previous = factory._runtime
    factory.set_pipeline_runtime(runtime)
    try:
        before = session_manager.get_pipeline_counters()["ser_invocations"]
        client = TestClient(app)
        with client.websocket_connect(f"/ws/audio/real_smoke?token={ws_token}") as ws:
            assert _receive_json(ws)["type"] == "connection_established"
            pcm = _to_pcm(_noise(1.0, LOUD_RMS, 3))
            frame = BYTES_PER_SECOND // 4
            for i in range(0, len(pcm), frame):
                ws.send_bytes(struct.pack("<I", i // frame) + pcm[i:i + frame])
            for _ in range(3):
                assert _receive_json(ws)["type"] in (
                    "chunk_processed", "chunk_decision", "moderation_event", "processing_status"
                )
            deadline = time.monotonic() + 120
            while session_manager.get_session("real_smoke").ser_invocations < 3:
                assert time.monotonic() < deadline, "inference worker did not drain"
                time.sleep(0.05)
        assert session_manager.get_pipeline_counters()["ser_invocations"] - before == 3
    finally:
        factory.set_pipeline_runtime(previous)
