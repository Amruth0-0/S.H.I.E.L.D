# S.H.I.E.L.D. Streaming Backend Infrastructure

FastAPI-based real-time audio streaming backend for **S.H.I.E.L.D. (Smart Harmful Interaction Evaluation and Live Detection)**.

This backend receives live audio streams over WebSockets, maintains a rolling PCM audio buffer, splits audio into 500ms chunks with 250ms overlap, applies Voice Activity Detection (VAD) to filter silent frames, and forwards speech chunks to the machine learning inference pipeline.

---

## 🚀 Features

- **FastAPI Core**: Low-latency REST endpoints & WebSocket server with OpenAPI/Swagger docs (`/docs`).
- **WebSocket Streaming Ingress**: Accepts raw 16kHz 16-bit mono PCM binary frames directly from client/native shell (`cpal` capture via Tauri IPC).
- **Session Authentication**: Token-based authentication on WebSocket connections.
- **Rolling Audio Buffer**: Memory-efficient rolling PCM window; dropped frames are counted from gaps in the shell `seq` header (`dropped_chunks`).
- **Audio Chunker Engine**: Splits continuous PCM into 500ms windows stepping forward by 250ms with timestamp tracking.
- **Voice Activity Detection**: Integrated WebRTC VAD (with energy RMS fallback) to filter silent audio before ML processing.
- **System Monitoring**: `/health`, `/status`, and `/sessions` REST endpoints for session statistics and uptime tracking.

---

## 📁 Directory Structure

```text
backend/
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI application entrypoint & middleware
│   ├── config.py              # Pydantic settings & audio contract
│   ├── logger.py              # Structured logging helper
│   ├── session_manager.py     # Session registry & metrics tracking
│   ├── audio_buffer.py        # Rolling PCM buffer
│   ├── chunk_processor.py     # 500ms/250ms overlap audio chunker
│   ├── vad.py                 # WebRTC VAD + RMS energy fallback
│   └── websocket.py           # Real-time WebSocket audio streaming endpoint
│
├── routes/
│   ├── health.py              # GET /health
│   └── status.py              # GET /status, GET /sessions
│
├── tests/
│   ├── __init__.py
│   └── test_streaming.py      # Automated pytest test suite
│
├── requirements.txt           # Python dependencies
└── README.md                  # Documentation
```

---

## 🛠️ Requirements & Setup

### Prerequisites
- Python 3.11+
- virtualenv or conda

### Installation

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## ⚙️ Configuration (.env)

Configuration parameters can be customized via environment variables or a `.env` file:

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Bind host address |
| `PORT` | `8000` | Bind port number |
| `AUTH_SECRET_TOKEN` | `shield_secret` | WebSocket secret authentication token |
| `SAMPLE_RATE` | `16000` | Audio sample rate (16 kHz) |
| `CHANNELS` | `1` | Audio channels (Mono) |
| `SAMPLE_WIDTH` | `2` | Bytes per sample (16-bit PCM = 2) |
| `CHUNK_DURATION_MS` | `500` | Chunk window length (ms) |
| `CHUNK_OVERLAP_MS` | `250` | Overlap window length (ms) |
| `VAD_MODE` | `3` | WebRTC VAD aggressiveness (0-3) |
| `VAD_SILENCE_THRESHOLD` | `0.1` | Minimum speech frame ratio threshold |

---

## 🏃 Running the Server

```bash
# Development mode with hot reload
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API documentation is available at:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 🔌 API Endpoints

### REST APIs

#### `GET /health`
Returns service uptime and readiness.
```json
{
  "status": "ok",
  "service": "S.H.I.E.L.D. Backend",
  "version": "0.1.0",
  "timestamp": 1723161000.0
}
```

#### `GET /status`
Returns system status and streaming metrics.
```json
{
  "status": "operational",
  "service": "S.H.I.E.L.D. Backend",
  "audio_config": {
    "sample_rate": 16000,
    "channels": 1,
    "chunk_duration_ms": 500,
    "overlap_ms": 250
  },
  "metrics": {
    "active_sessions_count": 1,
    "total_bytes_received": 64000,
    "total_chunks_produced": 7,
    "total_speech_chunks": 5,
    "total_dropped_chunks": 0
  }
}
```

#### `GET /sessions`
Returns detailed statistics for all active streaming sessions.

---

### WebSocket API

#### `ws://localhost:8000/ws/audio/{session_id}?token=shield_secret`

Stream raw 16kHz 16-bit mono binary PCM audio frames over WebSocket.

##### Server Responses

1. **Connection Established**:
```json
{
  "type": "connection_established",
  "session_id": "session_123",
  "sample_rate": 16000,
  "chunk_duration_ms": 500,
  "overlap_ms": 250
}
```

2. **Non-Silent Chunk Ready for ML Inference**:
```json
{
  "type": "chunk_processed",
  "chunk_id": "session_123_000001",
  "session_id": "session_123",
  "start_ms": 0.0,
  "end_ms": 500.0,
  "start_chunk_idx": 0,
  "end_chunk_idx": 1,
  "is_speech": true,
  "speech_ratio": 0.84,
  "status": "forwarded_to_inference"
}
```

   Decisions arrive later, from the per-session inference worker, as
   `chunk_decision` (backend action + inclusive absolute shell-seq range, for
   the native shell's intercept) followed by `moderation_event` (dashboard).

3. **Silent Chunk Filtered by VAD**:
```json
{
  "type": "chunk_filtered",
  "chunk_id": "session_123_000002",
  "session_id": "session_123",
  "start_ms": 250.0,
  "end_ms": 750.0,
  "is_speech": false,
  "speech_ratio": 0.02,
  "reason": "silence_vad"
}
```

---

## 🧪 Running Tests

Run the automated pytest suite:

```bash
pytest tests/test_streaming.py -v
```
