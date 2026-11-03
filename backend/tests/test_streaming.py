import pytest
import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from config.settings import settings
from services.audio_buffer import RollingAudioBuffer
from services.chunk_processor import AudioChunker
from services.vad import VoiceActivityDetector
from services.session_manager import session_manager


client = TestClient(app)


def _access_token(username: str = "streaming_user", password: str = "streamingpass1") -> str:
    client.post("/auth/register", json={"username": username, "password": password})
    resp = client.post("/auth/login", json={"username": username, "password": password})
    return resp.json()["tokens"]["access_token"]


def test_health_endpoint():
    """Verify GET /health returns HTTP 200 and valid JSON payload."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == settings.PROJECT_NAME


def test_status_and_sessions_endpoints():
    """Verify GET /status and (authenticated) GET /sessions return metrics."""
    res_status = client.get("/status")
    assert res_status.status_code == 200
    status_data = res_status.json()
    assert status_data["status"] == "operational"
    assert "metrics" in status_data

    res_sessions = client.get("/sessions", headers={"Authorization": f"Bearer {_access_token()}"})
    assert res_sessions.status_code == 200
    sessions_data = res_sessions.json()
    assert "sessions" in sessions_data


def test_audio_chunker_overlapping_windows():
    """
    Verify 500ms chunks with 250ms overlap generation.
    1 second of audio at 16kHz 16-bit mono = 32,000 bytes (16,000 samples).
    Chunks expected:
      - Chunk 1: 0ms to 500ms (bytes 0 - 16,000)
      - Chunk 2: 250ms to 750ms (bytes 8,000 - 24,000)
      - Chunk 3: 500ms to 1000ms (bytes 16,000 - 32,000)
    """
    buffer = RollingAudioBuffer(session_id="test_chunker_session")
    chunker = AudioChunker(session_id="test_chunker_session")

    # Generate 1 second of dummy PCM bytes (32,000 bytes)
    one_sec_pcm = b"\x01\x00" * 16000
    buffer.append(one_sec_pcm)

    chunks = chunker.process_buffer(buffer)

    assert len(chunks) == 3
    assert chunks[0]["start_ms"] == 0.0
    assert chunks[0]["end_ms"] == 500.0
    assert chunks[0]["is_overlap"] is False

    assert chunks[1]["start_ms"] == 250.0
    assert chunks[1]["end_ms"] == 750.0
    assert chunks[1]["is_overlap"] is True

    assert chunks[2]["start_ms"] == 500.0
    assert chunks[2]["end_ms"] == 1000.0
    assert chunks[2]["is_overlap"] is True

    # Check chunk byte size (16,000 bytes)
    for c in chunks:
        assert len(c["pcm_data"]) == settings.chunk_bytes


def test_chunker_shell_index_range_250ms_stride():
    """Window k spans the inclusive shell seq range (k-1, k): (0,1), (1,2), (2,3)."""
    buffer = RollingAudioBuffer(session_id="stride_test")
    chunker = AudioChunker(session_id="stride_test")

    for seq in range(4):
        chunker.ingest(seq, b"\x01\x00" * 4000, buffer)  # 4 × 250 ms

    chunks = chunker.process_buffer(buffer)

    assert len(chunks) == 3
    assert (chunks[0]["start_chunk_idx"], chunks[0]["end_chunk_idx"]) == (0, 1)
    assert (chunks[1]["start_chunk_idx"], chunks[1]["end_chunk_idx"]) == (1, 2)
    assert (chunks[2]["start_chunk_idx"], chunks[2]["end_chunk_idx"]) == (2, 3)


def test_early_session_chunk_indices_non_negative():
    """Without seq headers frames are assumed contiguous from seq 0."""
    buffer = RollingAudioBuffer(session_id="early_session")
    chunker = AudioChunker(session_id="early_session")

    buffer.append(b"\x01\x00" * 16000)  # 1 second of audio
    chunks = chunker.process_buffer(buffer)

    assert [(c["start_chunk_idx"], c["end_chunk_idx"]) for c in chunks] == [(0, 1), (1, 2), (2, 3)]


def test_chunker_uses_absolute_seq_after_reconnect():
    """A session that starts mid-stream (reconnect) keeps the shell's seqs."""
    buffer = RollingAudioBuffer(session_id="reconnect")
    chunker = AudioChunker(session_id="reconnect")

    chunks = []
    for seq in range(40, 44):
        chunker.ingest(seq, b"\x01\x00" * 4000, buffer)
        chunks += chunker.process_buffer(buffer)

    assert [(c["start_chunk_idx"], c["end_chunk_idx"]) for c in chunks] == [(40, 41), (41, 42), (42, 43)]
    assert chunker.dropped_frames == 0


def test_chunker_seq_gap_counts_drops_and_never_straddles():
    """A seq gap is a real drop: counted, and no window spans across it."""
    buffer = RollingAudioBuffer(session_id="gap")
    chunker = AudioChunker(session_id="gap")

    chunks = []
    for seq in (0, 1, 2, 5, 6, 7):
        chunker.ingest(seq, b"\x01\x00" * 4000, buffer)
        chunks += chunker.process_buffer(buffer)

    assert [(c["start_chunk_idx"], c["end_chunk_idx"]) for c in chunks] == [(0, 1), (1, 2), (5, 6), (6, 7)]
    assert chunker.dropped_frames == 2


def test_chunker_maps_uneven_frame_sizes_by_bytes():
    """Index ranges follow the bytes, not a one-seq-per-window assumption."""
    buffer = RollingAudioBuffer(session_id="uneven")
    chunker = AudioChunker(session_id="uneven")

    # 3 frames of 500 ms each → windows at 0, 250, 500, ... ms.
    chunks = []
    for seq in range(3):
        chunker.ingest(seq, b"\x01\x00" * 8000, buffer)
        chunks += chunker.process_buffer(buffer)

    assert [(c["start_chunk_idx"], c["end_chunk_idx"]) for c in chunks] == [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]


def test_voice_activity_detection():
    """Verify VAD filters silent PCM and accepts speech/tone PCM."""
    vad = VoiceActivityDetector(silence_threshold=0.1, engine="energy")

    # 500ms of pure silence (all zeros)
    silence_pcm = b"\x00" * settings.chunk_bytes
    is_speech, ratio = vad.is_speech_chunk(silence_pcm)
    assert not is_speech
    assert ratio < 0.1

    # 500ms of 440Hz sine wave (loud audio)
    sample_rate = 16000
    t = np.linspace(0, 0.5, 8000, False)
    sine_wave = (np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16)
    tone_pcm = sine_wave.tobytes()

    is_speech_tone, tone_ratio = vad.is_speech_chunk(tone_pcm)
    assert is_speech_tone is True
    assert tone_ratio >= 0.1


def test_websocket_audio_streaming():
    """Verify WebSocket authentication and PCM binary streaming lifecycle."""
    token = _access_token()
    created = client.post("/sessions", headers={"Authorization": f"Bearer {token}"})
    assert created.status_code == 201
    session_id = created.json()["session_id"]

    # 1. Test unauthorized connection rejection
    with pytest.raises(Exception):
        with client.websocket_connect(f"/ws/audio/{session_id}?token=invalid_token") as ws:
            pass

    # 2. Test authorized streaming
    with client.websocket_connect(f"/ws/audio/{session_id}?token={token}") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "connection_established"
        assert init_msg["session_id"] == session_id

        # Send 1 second of tone audio (32,000 bytes)
        sample_rate = 16000
        t = np.linspace(0, 1.0, 16000, False)
        tone_pcm = (np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16).tobytes()

        # Send 1 second of tone audio (32,000 bytes) as 4 × 250 ms frames,
        # each prefixed with its uint32-LE shell seq per the wire contract.
        import struct

        tone = tone_pcm
        for i in range(4):
            frame = struct.pack("<I", i) + tone[i * 8000 : (i + 1) * 8000]
            ws.send_bytes(frame)

        # Should receive chunk processing response messages
        msg1 = ws.receive_json()
        assert msg1["type"] in ("chunk_processed", "chunk_filtered")
        assert msg1["session_id"] == session_id
        assert msg1["start_ms"] == 0.0
        if msg1["type"] == "chunk_processed":
            # Acknowledgement only: decisions arrive later as chunk_decision.
            assert (msg1["start_chunk_idx"], msg1["end_chunk_idx"]) == (0, 1)
            assert "action" not in msg1
