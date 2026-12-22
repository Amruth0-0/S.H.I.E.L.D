"""
tests/test_sessions_api.py
──────────────────────────
GET /sessions/{id}/events, POST /sessions/{id}/analyze and
POST /sessions/{id}/analyze-text, plus the live ``processing_status`` feed.

The default runtime is replaced with deterministic mocks that trigger SER and
classify every transcript as toxic, so decisions are produced for speech.
"""

from __future__ import annotations

import io
import json
import struct
import uuid
import wave

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from config.settings import settings
from app.main import app
from services.session_manager import session_manager
from auth.jwt_handler import create_access_token
from pipeline import factory
from pipeline.asr_service import MockASRService
from pipeline.moderation_pipeline import ModerationPipeline
from pipeline.ser_service import MockSERInference
from pipeline.toxicity_service import MockToxicityInference

client = TestClient(app)
SR = settings.SAMPLE_RATE


# ── Fixtures / helpers ─────────────────────────────────────────────────────────

def _install(ser_conf: float, tox_label: str = "toxic", tox_conf: float = 0.90):
    pipeline = ModerationPipeline(
        ser=MockSERInference(forced_emotion="angry", forced_confidence=ser_conf, simulated_latency_ms=0),
        asr=MockASRService(forced_transcript="you are trash", simulated_latency_ms=0),
        toxicity=MockToxicityInference(forced_label=tox_label, forced_confidence=tox_conf, simulated_latency_ms=0),
    )
    runtime = factory.PipelineRuntime(
        mode="mock",
        models={s: factory.ModelStatus(True, "mock", mock=True) for s in ("ser", "asr", "toxicity")},
        pipeline=pipeline,
    )
    factory.set_pipeline_runtime(runtime)
    return runtime


@pytest.fixture
def toxic_runtime(monkeypatch):
    previous = factory._runtime
    # Deterministic fixed-threshold energy VAD.
    monkeypatch.setattr(settings, "VAD_ENGINE", "energy")
    monkeypatch.setattr(settings, "VAD_ENERGY_ADAPTIVE", False)
    # Event counts / stage order below assume the legacy debounce windows;
    # the utterance variants set PIPELINE_ASR_SEGMENTATION themselves.
    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "debounce")
    _install(ser_conf=0.90)
    yield
    factory.set_pipeline_runtime(previous)


@pytest.fixture
def calm_runtime(monkeypatch):
    previous = factory._runtime
    monkeypatch.setattr(settings, "VAD_ENGINE", "energy")
    monkeypatch.setattr(settings, "VAD_ENERGY_ADAPTIVE", False)
    # Test the SER gate itself: with the calm-speech fallback (default "idle",
    # D19) the untriggered upload would be transcribed too.
    monkeypatch.setattr(settings, "PIPELINE_ASR_FALLBACK", "off")
    _install(ser_conf=0.20)
    yield
    factory.set_pipeline_runtime(previous)


def _new_user(role: str | None = None) -> dict:
    username = f"sess_{uuid.uuid4().hex[:10]}"
    password = "sessionspass1"
    reg = client.post("/auth/register", json={"username": username, "password": password})
    assert reg.status_code == 201
    user = reg.json()["user"]
    if role is None:
        token = client.post("/auth/login", json={"username": username, "password": password}).json()["tokens"]["access_token"]
    else:
        token = create_access_token(user["id"], username, role)
    return {"id": user["id"], "token": token, "headers": {"Authorization": f"Bearer {token}"}}


def _tone(seconds: float, rate: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * 220 * t) * 0.6).astype(np.float32)


def _wav_bytes(samples: np.ndarray, rate: int = SR, channels: int = 1) -> bytes:
    pcm = (samples * 32767).astype("<i2")
    if channels == 2:
        pcm = np.repeat(pcm[:, None], 2, axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


async def _receive_with_timeout(stream, timeout: float):
    with anyio.fail_after(timeout):
        return await stream.receive()


def _receive_json(ws, timeout: float = 20.0) -> dict:
    """receive_json() that fails instead of hanging when nothing arrives."""
    message = ws.portal.call(_receive_with_timeout, ws._send_rx, timeout)
    ws._raise_on_close(message)
    return json.loads(message["text"])


def _analyze(user: dict, session_id: str, body: bytes, content_type: str = "audio/wav"):
    return client.post(
        f"/sessions/{session_id}/analyze",
        content=body,
        headers={**user["headers"], "Content-Type": content_type},
    )


@pytest.mark.parametrize("connect", [False, True], ids=["unconnected", "idle-websocket"])
def test_end_session_closes_and_persists(toxic_runtime, connect):
    alice = _new_user()
    with TestClient(app) as live_client:
        created = live_client.post("/sessions", headers=alice["headers"])
        assert created.status_code == 201
        session_id = created.json()["session_id"]
        if connect:
            with live_client.websocket_connect(f"/ws/audio/{session_id}?token={alice['token']}") as ws:
                assert _receive_json(ws)["type"] == "connection_established"
                ended = live_client.delete(f"/sessions/{session_id}", headers=alice["headers"])
                message = ws.portal.call(_receive_with_timeout, ws._send_rx, 3)
                assert message == {"type": "websocket.close", "code": 1000, "reason": "Session ended"}
        else:
            ended = live_client.delete(f"/sessions/{session_id}", headers=alice["headers"])

        assert ended.status_code == 200
        assert session_manager.get_session(session_id) is None
        detail = live_client.get(f"/history/sessions/{session_id}", headers=alice["headers"]).json()["session"]
        assert detail["is_active"] is False
        assert detail["ended_at"] is not None


# ── POST /sessions/{id}/analyze ────────────────────────────────────────────────

class TestAnalyzeAudio:
    @pytest.mark.parametrize(("seconds", "expected_chunks"), [(0.3, 1), (0.55, 2)])
    def test_partial_windows_cover_short_uploads_and_trailing_samples(
        self, toxic_runtime, monkeypatch, seconds, expected_chunks
    ):
        monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "utterance")
        alice = _new_user()
        session_id = f"upload_{uuid.uuid4().hex[:8]}"
        resp = _analyze(alice, session_id, _wav_bytes(_tone(seconds)))

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["chunksAnalyzed"] == body["speechChunks"] == expected_chunks
        assert body["action"] == "mute"
        assert body["events"][0]["endSec"] == pytest.approx(seconds)

    def test_clip_below_ser_minimum_is_rejected(self, toxic_runtime):
        alice = _new_user()
        session_id = f"upload_{uuid.uuid4().hex[:8]}"
        resp = _analyze(alice, session_id, _wav_bytes(_tone(0.05)))

        assert resp.status_code == 422
        assert "100 ms" in resp.json()["detail"]
        history = client.get(f"/history/sessions/{session_id}", headers=alice["headers"])
        assert history.status_code == 404

    def test_wav_upload_produces_persisted_events(self, toxic_runtime):
        alice = _new_user()
        session_id = f"upload_{uuid.uuid4().hex[:8]}"
        resp = _analyze(alice, session_id, _wav_bytes(_tone(3.0)))
        assert resp.status_code == 200, resp.text
        body = resp.json()

        # 3 s → 11 chunks of 500 ms with a 250 ms step; ASR debounce (1 s of new
        # audio) lets 3 of the triggered chunks through to a decision.
        assert body["chunksAnalyzed"] == 11
        assert body["speechChunks"] == 11
        assert body["durationSec"] == pytest.approx(3.0)
        assert len(body["events"]) == 3
        assert body["action"] == "mute"
        assert body["severity"] == "mute"
        assert body["toxicity"]["label"] == "toxic"
        assert body["transcript"].startswith("you are trash")
        assert body["eventId"] == body["events"][0]["id"]
        for event in body["events"]:
            assert event["sessionId"] == session_id
            assert event["action"] == "mute"
            assert event["reason"]
            assert event["startSec"] < event["endSec"]

        # Same ids/order come back from GET /events.
        events = client.get(f"/sessions/{session_id}/events", headers=alice["headers"])
        assert events.status_code == 200
        assert [e["id"] for e in events.json()] == [e["id"] for e in body["events"]]

        # The created session is owned by the uploader and closed.
        detail = client.get(f"/history/sessions/{session_id}", headers=alice["headers"]).json()["session"]
        assert detail["user_id"] == alice["id"]
        assert detail["is_active"] is False
        assert detail["chunks_produced"] == 11

    def test_wav_upload_in_utterance_mode_is_one_event_per_utterance(self, toxic_runtime, monkeypatch):
        monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "utterance")
        alice = _new_user()
        session_id = f"upload_{uuid.uuid4().hex[:8]}"
        # 2 s tone, 1 s silence, 1.5 s tone: two utterances, one ASR call each
        # (the second is flushed when the upload ends).  Chunks straddling a
        # speech edge count as speech, so each utterance gains 250 ms there.
        audio = np.concatenate([_tone(2.0), np.zeros(SR), _tone(1.5)])
        resp = _analyze(alice, session_id, _wav_bytes(audio))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert [(e["startSec"], e["endSec"]) for e in body["events"]] == [(0.0, 2.25), (2.75, 4.5)]
        assert all(e["action"] == "mute" for e in body["events"])

    def test_stereo_44k_wav_is_resampled(self, toxic_runtime):
        alice = _new_user()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", _wav_bytes(_tone(1.0, 44100), 44100, channels=2))
        assert resp.status_code == 200, resp.text
        assert resp.json()["durationSec"] == pytest.approx(1.0, abs=1e-3)

    def test_raw_pcm_octet_stream(self, toxic_runtime):
        alice = _new_user()
        pcm = (_tone(1.0) * 32767).astype("<i2").tobytes()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", pcm, "application/octet-stream")
        assert resp.status_code == 200, resp.text
        assert resp.json()["chunksAnalyzed"] == 3

    def test_short_pcm_starting_with_mpeg_sync_is_analyzed_as_pcm(self, toxic_runtime):
        alice = _new_user()
        samples = (_tone(0.3) * 32767).astype("<i2")
        samples[0] = -1
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", samples.tobytes(), "application/octet-stream")
        assert resp.status_code == 200, resp.text
        assert resp.json()["durationSec"] == pytest.approx(0.3)
        assert resp.json()["chunksAnalyzed"] == 1

    def test_no_trigger_returns_allow_summary(self, calm_runtime):
        alice = _new_user()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", _wav_bytes(_tone(1.0)))
        assert resp.status_code == 200
        body = resp.json()
        assert body["events"] == []
        assert body["action"] == "allow"
        assert body["severity"] == "safe"
        assert body["emotion"]["emotion"] == "angry"
        assert body["eventId"] == ""

    def test_silence_reports_no_speech(self, toxic_runtime):
        alice = _new_user()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", _wav_bytes(np.zeros(SR, dtype=np.float32)))
        assert resp.status_code == 200
        assert resp.json()["speechChunks"] == 0
        assert resp.json()["reason"] == "No speech detected."

    def test_garbage_is_415(self, toxic_runtime):
        alice = _new_user()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", b"definitely not audio", "audio/wav")
        assert resp.status_code == 415

    def test_odd_length_raw_pcm_is_415(self, toxic_runtime):
        alice = _new_user()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", b"\x00\x01\x02", "application/octet-stream")
        assert resp.status_code == 415

    def test_too_long_audio_is_413(self, toxic_runtime, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOAD_AUDIO_SECONDS", 0.5)
        alice = _new_user()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", _wav_bytes(_tone(1.0)))
        assert resp.status_code == 413

    def test_upload_body_above_general_cap_is_allowed(self, toxic_runtime, monkeypatch):
        monkeypatch.setattr(settings, "MAX_REQUEST_BODY_BYTES", 1000)
        alice = _new_user()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", _wav_bytes(_tone(0.5)))
        assert resp.status_code == 200

    def test_upload_body_above_upload_cap_is_413(self, toxic_runtime, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 1000)
        alice = _new_user()
        resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", _wav_bytes(_tone(0.5)))
        assert resp.status_code == 413

    def test_other_users_session_is_404(self, toxic_runtime):
        alice, bob = _new_user(), _new_user()
        session_id = f"upload_{uuid.uuid4().hex[:8]}"
        assert _analyze(alice, session_id, _wav_bytes(_tone(0.5))).status_code == 200
        assert _analyze(bob, session_id, _wav_bytes(_tone(0.5))).status_code == 404

    def test_upload_to_issued_session_keeps_it_active(self, toxic_runtime):
        alice = _new_user()
        session_id = client.post("/sessions", headers=alice["headers"]).json()["session_id"]
        assert _analyze(alice, session_id, _wav_bytes(_tone(0.5))).status_code == 200
        detail = client.get(f"/history/sessions/{session_id}", headers=alice["headers"]).json()["session"]
        assert detail["is_active"] is True

    def test_unauthenticated_is_401(self):
        resp = client.post("/sessions/x/analyze", content=b"RIFF", headers={"Content-Type": "audio/wav"})
        assert resp.status_code == 401

    def test_models_unavailable_is_503(self):
        alice = _new_user()
        previous = factory._runtime
        factory.set_pipeline_runtime(factory.PipelineRuntime(
            mode="real", models={"ser": factory.ModelStatus(False, "unavailable", error="missing")},
        ))
        try:
            resp = _analyze(alice, f"upload_{uuid.uuid4().hex[:8]}", _wav_bytes(_tone(0.5)))
        finally:
            factory.set_pipeline_runtime(previous)
        assert resp.status_code == 503


# ── POST /sessions/{id}/analyze-text ───────────────────────────────────────────

class TestAnalyzeText:
    def test_toxic_text_is_muted_and_persisted(self, toxic_runtime):
        alice = _new_user()
        session_id = f"text_{uuid.uuid4().hex[:8]}"
        resp = client.post(f"/sessions/{session_id}/analyze-text", json={"text": "you are trash"}, headers=alice["headers"])
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["action"] == "mute"
        assert body["transcript"] == "you are trash"
        assert "text-only" in body["reason"]
        events = client.get(f"/sessions/{session_id}/events", headers=alice["headers"]).json()
        assert [e["id"] for e in events] == [body["eventId"]]

    def test_safe_text_is_allowed(self, monkeypatch):
        previous = factory._runtime
        _install(ser_conf=0.2, tox_label="safe", tox_conf=0.95)
        try:
            alice = _new_user()
            resp = client.post(
                f"/sessions/text_{uuid.uuid4().hex[:8]}/analyze-text", json={"text": "hello there"}, headers=alice["headers"]
            )
        finally:
            factory.set_pipeline_runtime(previous)
        assert resp.status_code == 200
        assert resp.json()["action"] == "allow"
        assert resp.json()["severity"] == "safe"

    def test_empty_text_is_422(self, toxic_runtime):
        alice = _new_user()
        resp = client.post(f"/sessions/t_{uuid.uuid4().hex[:6]}/analyze-text", json={"text": ""}, headers=alice["headers"])
        assert resp.status_code == 422

    def test_other_users_session_is_404(self, toxic_runtime):
        alice, bob = _new_user(), _new_user()
        session_id = f"text_{uuid.uuid4().hex[:8]}"
        assert client.post(f"/sessions/{session_id}/analyze-text", json={"text": "a"}, headers=alice["headers"]).status_code == 200
        assert client.post(f"/sessions/{session_id}/analyze-text", json={"text": "a"}, headers=bob["headers"]).status_code == 404


# ── GET /sessions/{id}/events ──────────────────────────────────────────────────

class TestSessionEvents:
    def test_owner_and_admin_read_others_get_404(self, toxic_runtime):
        alice, bob, admin = _new_user(), _new_user(), _new_user(role="admin")
        session_id = f"events_{uuid.uuid4().hex[:8]}"
        client.post(f"/sessions/{session_id}/analyze-text", json={"text": "x"}, headers=alice["headers"])
        assert client.get(f"/sessions/{session_id}/events", headers=alice["headers"]).status_code == 200
        assert client.get(f"/sessions/{session_id}/events", headers=admin["headers"]).status_code == 200
        assert client.get(f"/sessions/{session_id}/events", headers=bob["headers"]).status_code == 404

    def test_missing_session_is_404(self):
        alice = _new_user()
        assert client.get("/sessions/does_not_exist_xyz/events", headers=alice["headers"]).status_code == 404

    def test_unauthenticated_is_401(self):
        assert client.get("/sessions/whatever/events").status_code == 401

    def test_event_shape_matches_frontend_contract(self, toxic_runtime):
        alice = _new_user()
        session_id = f"events_{uuid.uuid4().hex[:8]}"
        _analyze(alice, session_id, _wav_bytes(_tone(1.5)))
        events = client.get(f"/sessions/{session_id}/events", headers=alice["headers"]).json()
        assert events
        expected = {"id", "sessionId", "timestamp", "emotion", "toxicity", "transcript", "severity",
                    "action", "reason", "fusionScore", "latencyMs", "startSec", "endSec"}
        for event in events:
            assert expected <= event.keys()
            assert {"emotion", "confidence", "timestamp"} <= event["emotion"].keys()
            assert {"label", "confidence", "timestamp", "isToxic"} <= event["toxicity"].keys()
        assert [e["timestamp"] for e in events] == sorted(e["timestamp"] for e in events)


# ── processing_status over the live WebSocket ──────────────────────────────────

def test_live_stream_emits_processing_status(toxic_runtime, ws_token, monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_INFERENCE_QUEUE_SIZE", 64)
    monkeypatch.setattr(settings, "PIPELINE_STALE_CHUNK_SECONDS", 120.0)
    session_id = f"status_{uuid.uuid4().hex[:8]}"
    pcm = (_tone(1.5) * 32767).astype("<i2").tobytes()
    frame = SR * 2 // 4

    stages = []

    def stage_done(seen):
        assert len(seen) < 50, seen
        return seen[-1] == "decision"

    with client.websocket_connect(f"/ws/audio/{session_id}?token={ws_token}") as ws:
        assert _receive_json(ws)["type"] == "connection_established"
        for i in range(0, len(pcm), frame):
            ws.send_bytes(struct.pack("<I", i // frame) + pcm[i:i + frame])
        while True:
            message = _receive_json(ws)
            if message["type"] == "processing_status":
                payload = message["payload"]
                assert payload["sessionId"] == session_id
                assert isinstance(payload["chunkIndex"], int)
                stages.append(payload["stage"])
                if stage_done(stages):
                    break
        # Disconnecting mid-inference discards pending jobs; let the worker
        # drain all 5 chunks (it reports idle when its queue is empty) first.
        while not (session_manager.get_session(session_id).ser_invocations >= 5 and stages[-1] == "idle"):
            message = _receive_json(ws)
            if message["type"] == "processing_status":
                stages.append(message["payload"]["stage"])
                assert len(stages) < 50, stages
        first_decision = stages.index("decision") + 1
        stages = stages[:first_decision]

    assert stages[0] == "emotion_detection"
    # The first ASR'd chunk walks the full stage sequence.
    assert stages[-4:] == ["emotion_detection", "transcription", "toxicity_analysis", "decision"]
    # Stage changes only: no stage is sent twice in a row.
    assert all(a != b for a, b in zip(stages, stages[1:]))
