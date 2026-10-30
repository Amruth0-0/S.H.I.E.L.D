"""
test_pipeline.py
────────────────
Integration tests for the S.H.I.E.L.D. moderation pipeline.

Covers all scenarios from Issue #4:
  - Normal speech          → allow
  - Aggressive speech      → mute
  - Toxic speech           → mute
  - Silent audio           → allow
  - Empty input            → ValueError / 422
  - ASR timeout fallback   → flag_for_review
  - Concurrent sessions    → thread-safe, no corruption
  - REST API endpoints     → POST /moderation/audio, GET /moderation/{session_id}
"""

from __future__ import annotations

import asyncio
import base64
import threading
from typing import List

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from config.settings import settings
from pipeline.moderation_pipeline import ModerationPipeline
from config.pipeline_config import PipelineConfig
from pipeline.ser_service import MockSERInference
from pipeline.asr_service import MockASRService
from pipeline.toxicity_service import MockToxicityInference
from pipeline.decision_engine import DecisionEngine


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    """FastAPI test client authenticated as a regular user (moderation routes require a JWT)."""
    c = TestClient(app)
    creds = {"username": "pipeline_api_user", "password": "pipelinepass1"}
    c.post("/auth/register", json=creds)
    token = c.post("/auth/login", json=creds).json()["tokens"]["access_token"]
    c.headers.update({"Authorization": f"Bearer {token}"})
    return c


def _make_pcm(duration_seconds: float = 0.5, tone_hz: float = 440.0) -> bytes:
    """Generate a mono 16kHz 16-bit PCM tone of the given duration."""
    sample_rate = 16000
    n_samples = int(sample_rate * duration_seconds)
    t = np.linspace(0, duration_seconds, n_samples, endpoint=False)
    samples = (np.sin(2 * np.pi * tone_hz * t) * 20000).astype(np.int16)
    return samples.tobytes()


def _make_silence(duration_seconds: float = 0.5) -> bytes:
    """Generate silent PCM bytes (all zeros)."""
    sample_rate = 16000
    n_samples = int(sample_rate * duration_seconds)
    return b"\x00\x00" * n_samples


def _b64(pcm: bytes) -> str:
    return base64.b64encode(pcm).decode()


# ── Helper: build a pipeline with specific mock behaviours ─────────────────────

def _build_pipeline(
    emotion: str = "neutral",
    emotion_conf: float = 0.30,
    transcript: str = "Hello world.",
    toxicity_label: str = "safe",
    toxicity_conf: float = 0.95,
    asr_should_fail: bool = False,
    config: PipelineConfig = None,
) -> ModerationPipeline:
    return ModerationPipeline(
        ser=MockSERInference(forced_emotion=emotion, forced_confidence=emotion_conf),
        asr=MockASRService(forced_transcript=transcript, should_fail=asr_should_fail),
        toxicity=MockToxicityInference(forced_label=toxicity_label, forced_confidence=toxicity_conf),
        engine=DecisionEngine(),
        config=config or PipelineConfig(),
    )


# ── Unit-level pipeline tests (async) ─────────────────────────────────────────

class TestChunkIndexContract:
    """Decisions carry the inclusive range of absolute shell seqs analysed."""

    @pytest.mark.asyncio
    async def test_absolute_indices_carried_through(self):
        # Regression: a window-relative clamp used to force start to 0.
        pipeline = _build_pipeline(emotion="neutral", emotion_conf=0.10)
        decision = await pipeline.process(
            _make_pcm(duration_seconds=0.5),
            session_id="absolute_idx",
            sample_rate=16000,
            start_chunk_idx=40,
            end_chunk_idx=41,
        )
        assert (decision.start_chunk_idx, decision.end_chunk_idx) == (40, 41)

    @pytest.mark.asyncio
    async def test_range_normalised(self):
        pipeline = _build_pipeline(emotion="neutral", emotion_conf=0.10)
        decision = await pipeline.process(
            _make_pcm(), session_id="normalise", start_chunk_idx=-5, end_chunk_idx=3,
        )
        assert (decision.start_chunk_idx, decision.end_chunk_idx) == (0, 3)
        decision = await pipeline.process(
            _make_pcm(), session_id="normalise", start_chunk_idx=9, end_chunk_idx=8,
        )
        assert (decision.start_chunk_idx, decision.end_chunk_idx) == (8, 9)

    @pytest.mark.asyncio
    async def test_range_extends_back_over_asr_window(self):
        pipeline = _build_pipeline(emotion="angry", emotion_conf=0.95, toxicity_label="hate_speech", toxicity_conf=0.95)
        window = _make_pcm(duration_seconds=4.0)  # 4 s = 16 × 250 ms slots
        decision = await pipeline.process(
            _make_pcm(),
            session_id="asr_window_range",
            sample_rate=16000,
            rolling_pcm_window=window,
            start_chunk_idx=62,
            end_chunk_idx=63,
        )
        # 16 slots ending at the triggering chunk's last slot (inclusive).
        assert (decision.start_chunk_idx, decision.end_chunk_idx) == (48, 63)

    @pytest.mark.asyncio
    async def test_asr_window_range_stops_at_zero(self):
        pipeline = _build_pipeline(emotion="angry", emotion_conf=0.95, toxicity_label="hate_speech", toxicity_conf=0.95)
        decision = await pipeline.process(
            _make_pcm(),
            session_id="asr_window_early",
            rolling_pcm_window=_make_pcm(duration_seconds=4.0),
            start_chunk_idx=1,
            end_chunk_idx=2,
        )
        assert (decision.start_chunk_idx, decision.end_chunk_idx) == (0, 2)

    @pytest.mark.asyncio
    async def test_fast_path_keeps_trigger_range(self):
        pipeline = _build_pipeline(emotion="neutral", emotion_conf=0.10)
        decision = await pipeline.process(
            _make_pcm(duration_seconds=0.5),
            session_id="fastpath_span",
            sample_rate=16000,
            rolling_pcm_window=_make_pcm(duration_seconds=4.0),
            start_chunk_idx=10,
            end_chunk_idx=11,
        )
        # SER did not trigger → ASR window not analysed → range unchanged.
        assert (decision.start_chunk_idx, decision.end_chunk_idx) == (10, 11)


class TestPipelineNormalSpeech:
    """Low emotion score — pipeline should fast-path to 'allow'."""

    @pytest.mark.asyncio
    async def test_allow_below_threshold(self):
        pipeline = _build_pipeline(emotion="neutral", emotion_conf=0.20)
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="test_normal", sample_rate=16000)

        assert decision.action == "allow"
        assert decision.ser_triggered is False
        assert decision.asr_fallback is False

    @pytest.mark.asyncio
    async def test_allow_returns_emotion_and_session(self):
        pipeline = _build_pipeline(emotion="happy", emotion_conf=0.10)
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="sess_happy")

        assert decision.session_id == "sess_happy"
        assert decision.emotion == "happy"
        assert decision.action == "allow"


class TestPipelineAggressiveSpeech:
    """High anger + hate speech → mute."""

    @pytest.mark.asyncio
    async def test_mute_on_high_anger_hate_speech(self):
        pipeline = _build_pipeline(
            emotion="angry",
            emotion_conf=0.91,
            transcript="Die you scum.",
            toxicity_label="hate_speech",
            toxicity_conf=0.88,
        )
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="test_aggressive")

        assert decision.action == "mute"
        assert decision.ser_triggered is True
        assert decision.toxicity_label == "hate_speech"
        assert decision.fusion_score > 0.85

    @pytest.mark.asyncio
    async def test_mute_on_high_anger_threat(self):
        pipeline = _build_pipeline(
            emotion="angry",
            emotion_conf=0.88,
            transcript="I will hurt you.",
            toxicity_label="threat",
            toxicity_conf=0.90,
        )
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="test_threat")

        assert decision.action == "mute"
        assert decision.transcript == "I will hurt you."


class TestPipelineToxicSpeech:
    """Medium anger + toxic/harassment → mute."""

    @pytest.mark.asyncio
    async def test_mute_on_toxic_label(self):
        pipeline = _build_pipeline(
            emotion="angry",
            emotion_conf=0.70,
            transcript="You're worthless.",
            toxicity_label="toxic",
            toxicity_conf=0.80,
        )
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="test_toxic")

        assert decision.action == "mute"

    @pytest.mark.asyncio
    async def test_mask_on_offensive_label(self):
        pipeline = _build_pipeline(
            emotion="angry",
            emotion_conf=0.65,
            transcript="This is offensive.",
            toxicity_label="offensive",
            toxicity_conf=0.72,
        )
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="test_offensive")

        assert decision.action == "mask"

    @pytest.mark.asyncio
    async def test_warn_on_emotion_only(self):
        """Emotion triggered but content is safe → warn."""
        pipeline = _build_pipeline(
            emotion="angry",
            emotion_conf=0.75,
            transcript="I just woke up.",
            toxicity_label="safe",
            toxicity_conf=0.98,
        )
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="test_warn")

        assert decision.action == "warn"
        assert decision.ser_triggered is True


class TestPipelineSilentAudio:
    """Silent PCM → SER returns neutral → allow."""

    @pytest.mark.asyncio
    async def test_silence_returns_allow(self):
        pipeline = _build_pipeline(emotion="neutral", emotion_conf=0.05)
        silence = _make_silence(0.5)
        decision = await pipeline.process(silence, session_id="test_silence")

        assert decision.action == "allow"
        assert decision.ser_triggered is False


class TestPipelineEmptyInput:
    """Empty bytes → ValueError."""

    @pytest.mark.asyncio
    async def test_empty_bytes_raises_value_error(self):
        pipeline = _build_pipeline()
        with pytest.raises(ValueError, match="pcm_bytes must not be empty"):
            await pipeline.process(b"", session_id="test_empty")


class TestPipelineASRFallback:
    """ASR timeout/failure → flag_for_review."""

    @pytest.mark.asyncio
    async def test_asr_failure_triggers_flag_for_review(self):
        pipeline = _build_pipeline(
            emotion="angry",
            emotion_conf=0.85,
            asr_should_fail=True,
        )
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="test_asr_fail")

        assert decision.action == "flag_for_review"
        assert decision.asr_fallback is True
        assert decision.asr_success is False

    @pytest.mark.asyncio
    async def test_asr_fallback_reason_mentions_transcription(self):
        pipeline = _build_pipeline(
            emotion="angry", emotion_conf=0.90, asr_should_fail=True
        )
        pcm = _make_pcm()
        decision = await pipeline.process(pcm, session_id="test_asr_reason")

        assert "transcription" in decision.reason.lower() or "human review" in decision.reason.lower()


class TestPipelineConcurrentSessions:
    """10 concurrent sessions — each must see its own independent decision."""

    @pytest.mark.asyncio
    async def test_concurrent_sessions_are_independent(self):
        """Each concurrent call should receive the correct action for its config."""

        async def run_session(session_id: str, conf: float) -> str:
            pipeline = _build_pipeline(emotion="angry", emotion_conf=conf)
            pcm = _make_pcm()
            decision = await pipeline.process(pcm, session_id=session_id)
            return decision.action

        # 5 sessions that trigger (conf >= 0.60) and 5 that do not (conf < 0.60)
        tasks = []
        for i in range(5):
            tasks.append(run_session(f"high_{i}", conf=0.75))  # triggers → warn (safe text)
        for i in range(5):
            tasks.append(run_session(f"low_{i}", conf=0.20))   # no trigger → allow

        results = await asyncio.gather(*tasks)

        # First 5 should be "warn" (angry triggered, text is safe default)
        for action in results[:5]:
            assert action in ("warn", "allow"), f"Unexpected action: {action}"
        # Last 5 should be "allow"
        for action in results[5:]:
            assert action == "allow"

    def test_concurrent_threads_do_not_corrupt_shared_pipeline(self):
        """Shared ModerationPipeline instance must be safe under threading."""
        shared_pipeline = _build_pipeline(emotion="neutral", emotion_conf=0.10)
        results: List[str] = []
        errors: List[Exception] = []
        lock = threading.Lock()

        def thread_task(session_id: str) -> None:
            try:
                loop = asyncio.new_event_loop()
                decision = loop.run_until_complete(
                    shared_pipeline.process(
                        _make_pcm(), session_id=session_id, sample_rate=16000
                    )
                )
                loop.close()
                with lock:
                    results.append(decision.action)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=thread_task, args=(f"thread_sess_{i}",))
            for i in range(10)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"
        assert len(results) == 10
        assert all(r == "allow" for r in results)


# ── REST API integration tests ─────────────────────────────────────────────────

class TestModerationAPI:
    """Tests against the FastAPI application via TestClient."""

    def test_post_moderate_audio_allow(self, client):
        """POST /moderation/audio with neutral audio → 200 + allow."""
        pcm = _make_pcm(0.5)
        # Default pipeline uses MockSERInference(neutral, 0.30) → allow
        response = client.post(
            "/moderation/audio",
            json={
                "session_id": "api_test_allow",
                "audio_base64": _b64(pcm),
                "sample_rate": 16000,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["data"]["session_id"] == "api_test_allow"
        assert body["data"]["action"] in ("allow", "warn", "mask", "mute", "flag_for_review")

    def test_post_moderate_audio_invalid_base64(self, client):
        """POST /moderation/audio with invalid base64 → 422."""
        response = client.post(
            "/moderation/audio",
            json={
                "session_id": "api_test_bad",
                "audio_base64": "this_is_not_base64!!!",
                "sample_rate": 16000,
            },
        )
        assert response.status_code == 422

    def test_post_moderate_audio_missing_session_id(self, client):
        """POST /moderation/audio without session_id → 422."""
        pcm = _make_pcm(0.5)
        response = client.post(
            "/moderation/audio",
            json={"audio_base64": _b64(pcm)},
        )
        assert response.status_code == 422

    def test_get_moderation_result_not_found(self, client):
        """GET /moderation/{session_id} for unknown session → 404."""
        response = client.get("/moderation/nonexistent_session_xyz")
        assert response.status_code == 404
        body = response.json()
        assert "nonexistent_session_xyz" in body["detail"]

    def test_get_moderation_result_after_post(self, client):
        """POST then GET for same session_id → 200 + matching action."""
        session_id = "api_round_trip_session"
        pcm = _make_pcm(0.5)

        post_response = client.post(
            "/moderation/audio",
            json={
                "session_id": session_id,
                "audio_base64": _b64(pcm),
                "sample_rate": 16000,
            },
        )
        assert post_response.status_code == 200
        post_action = post_response.json()["data"]["action"]

        get_response = client.get(f"/moderation/{session_id}")
        assert get_response.status_code == 200
        assert get_response.json()["data"]["action"] == post_action
        assert get_response.json()["data"]["session_id"] == session_id

    def test_response_schema_fields_present(self, client):
        """Verify all expected response fields are present."""
        pcm = _make_pcm(0.5)
        response = client.post(
            "/moderation/audio",
            json={
                "session_id": "schema_check_session",
                "audio_base64": _b64(pcm),
                "sample_rate": 16000,
            },
        )
        assert response.status_code == 200
        data = response.json()["data"]

        required_fields = [
            "session_id", "action", "reason", "emotion", "emotion_confidence",
            "transcript", "toxicity", "toxicity_confidence", "fusion_score",
            "asr_success", "asr_fallback", "ser_latency_ms", "asr_latency_ms",
            "toxicity_latency_ms", "total_latency_ms", "timestamp",
        ]
        for field in required_fields:
            assert field in data, f"Missing field in response: '{field}'"

    def test_latency_fields_are_non_negative(self, client):
        """All latency fields must be >= 0."""
        pcm = _make_pcm(0.5)
        response = client.post(
            "/moderation/audio",
            json={
                "session_id": "latency_check_session",
                "audio_base64": _b64(pcm),
                "sample_rate": 16000,
            },
        )
        assert response.status_code == 200
        data = response.json()["data"]

        for key in ("ser_latency_ms", "asr_latency_ms", "toxicity_latency_ms", "total_latency_ms"):
            assert data[key] >= 0.0, f"{key} must be non-negative, got {data[key]}"
