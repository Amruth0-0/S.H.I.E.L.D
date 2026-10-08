# S.H.I.E.L.D. — Frontend ↔ Backend Pipeline Connection Map

> **Purpose:** Reference document for connecting frontend services to backend endpoints.  
> Every source path, URL, protocol, and data contract is listed here.

---

## 1. Environment Variables (Wire These First)

### Frontend — `frontend/.env`
```env
VITE_API_BASE_URL=http://localhost:8000
VITE_WS_BASE_URL=ws://localhost:8000
VITE_AUTH_TOKEN=shield_secret
VITE_USE_MOCK_WS=false
```

### Backend — `backend/.env`
```env
AUTH_SECRET_TOKEN=shield_secret
HOST=0.0.0.0
PORT=8000
```

> ⚠️ Both sides **must share the same `AUTH_SECRET_TOKEN`** — the WebSocket handshake is rejected if they differ.

---

## 2. REST API Connections

| Frontend Source | Function | HTTP Method | Backend Endpoint | Backend Source |
|---|---|---|---|---|
| `frontend/src/services/api.service.ts` | `healthApi.check()` | `GET` | `/health` | `backend/routes/health.py` |
| `frontend/src/services/api.service.ts` | `sessionApi.list()` | `GET` | `/sessions` | `backend/routes/status.py` |
| `frontend/src/services/api.service.ts` | `sessionApi.create()` | `POST` | `/sessions` | `backend/routes/status.py` *(stub — needs implementation)* |
| `frontend/src/services/api.service.ts` | `sessionApi.get(id)` | `GET` | `/sessions/:id` | `backend/routes/status.py` *(stub)* |
| `frontend/src/services/api.service.ts` | `sessionApi.end(id)` | `DELETE` | `/sessions/:id` | `backend/routes/status.py` *(stub)* |
| `frontend/src/services/api.service.ts` | `eventsApi.list(sessionId)` | `GET` | `/sessions/:id/events` | *(not yet implemented)* |
| `frontend/src/services/api.service.ts` | `moderationApi.uploadFile()` | `POST` multipart | `/sessions/:id/analyze` | *(not yet implemented)* |

### Backend REST Response Shapes

**`GET /health`** → `backend/routes/health.py`
```json
{
  "status": "ok",
  "service": "S.H.I.E.L.D. Backend",
  "version": "0.1.0",
  "pipeline": {
    "mode": "real",
    "ready": true,
    "models": {
      "ser":      { "loaded": true, "implementation": "RealSERInference", "mock": false, "detail": "ser_w2v_full_int8.onnx, T(degraded)=1.000, trigger P(angry|disgust|fearful)>=0.40", "error": null },
      "asr":      { "loaded": true, "implementation": "WhisperASRService", "mock": false, "detail": "whisper-tiny", "error": null },
      "toxicity": { "loaded": true, "implementation": "RealToxicityInference", "mock": false, "detail": "toxicity_model_int8.onnx", "error": null }
    }
  },
  "counters": { "speech_chunks": 120, "asr_invocations": 9, "asr_per_speech_chunk": 0.075, "...": 0 }
}
```
`status` is `"degraded"` when any model failed to load. `GET /health/ready` returns 200 / 503 for readiness probes.

**`GET /status`** → `backend/routes/status.py`
```json
{
  "status": "operational",
  "metrics": {
    "active_sessions_count": 1,
    "total_bytes_received": 32000,
    "total_chunks_produced": 3,
    "total_speech_chunks": 2,
    "total_dropped_chunks": 0
  }
}
```

**`GET /sessions`** → `backend/routes/status.py`
```json
{
  "sessions": [
    {
      "session_id": "abc123",
      "duration_seconds": 12.5,
      "bytes_received": 64000,
      "chunks_produced": 6,
      "speech_chunks": 4,
      "dropped_chunks": 0,
      "is_active": true
    }
  ]
}
```

---

## 3. WebSocket Connection

### Frontend Source
```
frontend/src/services/websocket.service.ts   ← Singleton WS client
frontend/src/hooks/useWebSocket.ts           ← React hook that wraps wsService
frontend/src/hooks/useAudioStream.ts         ← Initiates WS + streams PCM audio
```

### Backend Source
```
backend/app/websocket.py                     ← WebSocket endpoint handler
backend/app/audio_buffer.py                  ← Rolling PCM buffer
backend/app/chunk_processor.py              ← 500ms/250ms chunk extractor
backend/app/vad.py                           ← Voice Activity Detection
backend/app/session_manager.py              ← Session lifecycle & auth
```

### WebSocket URL Pattern
```
ws://localhost:8000/ws/audio/{session_id}?token={AUTH_TOKEN}
```

**Example:**
```
ws://localhost:8000/ws/audio/session-abc123?token=shield_secret
```

### Connection Sequence

```
Frontend                                         Backend
   |                                                |
   |  WS Connect: /ws/audio/{id}?token=...         |
   | ---------------------------------------------> |
   |                                                | validate_token()
   |                                                | create_session()
   |  { type: "connection_established",             |
   |    session_id, sample_rate: 16000,             |
   |    chunk_duration_ms: 500,                     |
   |    overlap_ms: 250 }                           |
   | <--------------------------------------------- |
   |                                                |
   |  Binary PCM frame (raw bytes, 16kHz 16-bit)   |
   | ---------------------------------------------> |
   |                                                | buffer.append(pcm)
   |                                                | chunker.process_buffer()
   |                                                | vad.is_speech_chunk()
   |                                                |
   |  { type: "chunk_processed",                   |  <- if speech detected
   |    chunk_id, session_id,                       |
   |    start_ms, end_ms,                           |
   |    is_speech: true,                            |
   |    speech_ratio: 0.85,                         |
   |    start_chunk_idx, end_chunk_idx,             |
   |    status: "forwarded_to_inference" }          |
   | <--------------------------------------------- |
   |                                                | (inference worker, async)
   |  { type: "chunk_decision",                    |  <- when SER triggers
   |    start_chunk_idx, end_chunk_idx, action }    |     → shell intercept
   |  { type: "moderation_event", payload }        |     → dashboard
   | <--------------------------------------------- |
   |                                                |
   |  { type: "chunk_filtered",                    |  <- if silence
   |    chunk_id, session_id,                       |
   |    is_speech: false,                           |
   |    speech_ratio: 0.01,                         |
   |    reason: "silence_vad" }                     |
   | <--------------------------------------------- |
```

### Audio Format Contract (Both Sides Must Match)
| Property | Value | Defined In |
|---|---|---|
| Sample Rate | `16000 Hz` | `backend/app/config.py -> SAMPLE_RATE` |
| Channels | `1` (Mono) | `backend/app/config.py -> CHANNELS` |
| Bit Depth | `16-bit PCM` | `backend/app/config.py -> SAMPLE_WIDTH = 2` |
| Chunk Window | `500 ms` | `backend/app/config.py -> CHUNK_DURATION_MS` |
| Chunk Overlap | `250 ms` | `backend/app/config.py -> CHUNK_OVERLAP_MS` |
| Chunk Size (bytes) | `16,000 bytes` | `config.chunk_bytes = 16000*0.5*2` |
| Step (bytes) | `8,000 bytes` | `config.step_bytes = chunk - overlap` |

---

## 4. Inference Pipeline WebSocket Messages

`moderation_event` is emitted by `backend/app/inference_worker.py` for every decision on the
ASR path (SER triggered). `processing_status` is not emitted yet. If the moderation models are
not loaded, `/ws/audio/{id}` sends `{"type": "error", "payload": {"code": "models_unavailable", ...}}`
and closes with code 1011.

### `moderation_event` (Backend -> Frontend)
```json
{
  "type": "moderation_event",
  "payload": {
    "id": "uuid-v4",
    "sessionId": "session-abc",
    "timestamp": "2025-01-01T12:00:00.000Z",
    "emotion": {
      "emotion": "angry",
      "confidence": 0.91,
      "timestamp": "..."
    },
    "toxicity": {
      "label": "harassment",
      "confidence": 0.78,
      "timestamp": "..."
    },
    "transcript": "You're the worst player I've ever seen.",
    "severity": "flag",
    "action": "flag",
    "latencyMs": 145
  }
}
```

### `processing_status` (Backend -> Frontend)
```json
{
  "type": "processing_status",
  "payload": {
    "stage": "emotion_detection",
    "sessionId": "session-abc",
    "chunkIndex": 12,
    "elapsedMs": 350
  }
}
```

**Valid stages:** `idle` | `capturing` | `emotion_detection` | `transcription` | `toxicity_analysis` | `decision`
**Defined in:** `frontend/src/types/index.ts -> ProcessingStage`

---

## 5. Full Source Path Reference

### Backend
```
backend/
├── app/
│   ├── __init__.py             <- Package marker
│   ├── main.py                 <- FastAPI app entry, CORS, router registration
│   ├── config.py               <- All settings (Pydantic BaseSettings)
│   ├── logger.py               <- Structured logger setup
│   ├── websocket.py            <- WS endpoint /ws/audio/{session_id}
│   ├── audio_buffer.py         <- RollingAudioBuffer (PCM accumulation)
│   ├── chunk_processor.py      <- AudioChunker (500ms/250ms extractor)
│   ├── vad.py                  <- VoiceActivityDetector (WebRTC + RMS fallback)
│   └── session_manager.py      <- SessionManager (auth, lifecycle, metrics)
├── routes/
│   ├── health.py               <- GET /health
│   └── status.py               <- GET /status, GET /sessions
├── tests/
│   └── test_streaming.py       <- Pytest: health, chunker, VAD, WS streaming
├── requirements.txt            <- Python dependencies
└── .env                        <- Runtime secrets (not committed)
```

### Frontend
```
frontend/src/
├── types/
│   └── index.ts                <- ALL shared TypeScript types (single source of truth)
│
├── services/
│   ├── api.service.ts          <- REST API calls (healthApi, sessionApi, eventsApi, moderationApi)
│   ├── websocket.service.ts    <- Singleton WS client with reconnect
│   ├── nativeAudioBridge.ts    <- Tauri IPC bridge for mic/system audio
│   ├── demo.service.ts         <- In-browser pipeline simulation (no backend needed)
│   ├── demo-scenarios.ts       <- 17 curated moderation scenarios (data)
│   └── mock-ws.service.ts      <- Env-var headless mock (VITE_USE_MOCK_WS=true)
│
├── hooks/
│   ├── useWebSocket.ts         <- Subscribes to wsService events
│   ├── useAudioStream.ts       <- Mic capture + PCM streaming to backend WS
│   ├── useNativeAudio.ts       <- Tauri audio capture lifecycle
│   ├── useModerationEvents.ts  <- Accumulates moderation_event messages
│   ├── useProcessingStatus.ts  <- Listens to processing_status messages
│   ├── useSessions.ts          <- REST session CRUD
│   ├── useFileUpload.ts        <- Audio file upload with progress
│   ├── useHealthCheck.ts       <- Polls /health endpoint
│   └── useSystemStatus.ts      <- Aggregates service health states
│
├── context/
│   ├── ModerationContext.tsx   <- Provides events, stats, latestEvent globally
│   ├── SessionContext.tsx       <- Provides activeSession, startSession, endSession
│   └── DemoContext.tsx         <- Provides isDemoMode, startDemo, stopDemo
│
├── pages/
│   ├── HomePage.tsx            <- Route: /          (Landing + demo entry)
│   ├── ConsolePage.tsx         <- Route: /console   (Primary live moderation view)
│   ├── UploadPage.tsx          <- Route: /upload    (File analysis)
│   ├── SessionsPage.tsx        <- Route: /sessions  (Session list)
│   ├── SessionDetailPage.tsx   <- Route: /sessions/:id
│   ├── AnalyticsPage.tsx       <- Route: /analytics
│   ├── SettingsPage.tsx        <- Route: /settings
│   └── NotFoundPage.tsx        <- Route: *
│
├── components/
│   ├── layout/                 <- AppLayout, Navbar, Sidebar
│   ├── AlertBanner/            <- High-severity alert notification
│   ├── AudioPlayer/            <- Session audio playback with flagged segments
│   ├── AudioSessionControls/   <- Start/Stop session buttons
│   ├── AudioUploader/          <- Drag-and-drop file upload
│   ├── AudioWaveform/          <- Live mic waveform visualizer
│   ├── ConnectionStatus/       <- WS connection indicator
│   ├── DecisionCard/           <- Last moderation decision + reason
│   ├── EmotionBadge/           <- Emotion label chip
│   ├── EmotionChart/           <- Recharts line chart (emotion over time)
│   ├── ExportButton/           <- JSON session export
│   ├── Loader/                 <- Loading spinner
│   ├── ModerationCard/         <- Single event card
│   ├── ModerationTimeline/     <- Scrollable event feed
│   ├── OverlayToggle/          <- UI overlay controls
│   ├── ProcessingPipeline/     <- Animated pipeline stage indicator
│   ├── SessionCard/            <- Session list item
│   ├── StatCard/               <- Single metric (total/safe/warn/flag)
│   ├── StatusBadge/            <- Online/Offline status pill
│   ├── StatusCard/             <- Service health card
│   ├── SystemStatus/           <- Full system health panel
│   ├── ToxicityChart/          <- Recharts area chart (toxicity over time)
│   ├── ToxicityMeter/          <- Score gauge component
│   └── TranscriptViewer/       <- Scrollable transcript with highlights
│
├── utils/
│   └── formatters.ts           <- Time, score, severity, emotion formatting helpers
│
├── routes.tsx                  <- React Router v7 route definitions
├── App.tsx                     <- Root component with Providers
├── main.tsx                    <- Vite entry point
└── index.css                   <- Global Tailwind CSS styles
```

---

## 6. How to Connect When Adding ML Models

When you add the SER / Whisper / Toxicity models to `backend/app/`, follow this wiring:

### Step 1 — Create the inference module
```
backend/app/inference/
├── __init__.py
├── ser_model.py          <- SER: input PCM bytes -> emotion + confidence
├── asr_model.py          <- ASR: input PCM bytes -> transcript string
├── toxicity_model.py     <- Toxicity: input text -> label + confidence
└── decision_engine.py    <- Input (emotion, toxicity) -> severity + action
```

### Step 2 — Plug into `backend/app/websocket.py`
Replace the current stub `"status": "forwarded_to_inference"` block with:
```python
from app.inference.ser_model import ser_model
from app.inference.decision_engine import decide

emotion_result = await ser_model.predict(chunk["pcm_data"])
if emotion_result.is_high_risk:
    from app.inference.asr_model import asr_model
    from app.inference.toxicity_model import toxicity_model
    transcript = await asr_model.transcribe(chunk["pcm_data"])
    toxicity_result = await toxicity_model.classify(transcript)
    decision = decide(emotion_result, toxicity_result)
    await websocket.send_json({
        "type": "moderation_event",
        "payload": decision.to_dict()
    })
```

### Step 3 — Frontend receives automatically
The frontend `useWebSocket.ts` hook already listens for `moderation_event` messages.
`useModerationEvents.ts` accumulates them.
`ModerationContext.tsx` distributes them to all components.
**No frontend changes needed** — just emit the correct JSON shape.

---

## 7. Git Branch Strategy

```
main                          <- Stable, reviewed code only
feat/issue-6-dashboard        <- Current active branch
feat/ml-ser-model             <- Future: SER model training + integration
feat/ml-asr-whisper           <- Future: Whisper ASR integration
feat/ml-toxicity-bert         <- Future: DistilBERT toxicity classifier
feat/ml-decision-engine       <- Future: Score fusion + action logic
feat/tauri-native-shell       <- Future: Desktop app audio capture
```

### Commands to Push Current Branch
```powershell
git add .
git commit -m "feat: add demo service, contexts, fix lint warnings, add pipeline docs"
git push origin feat/issue-6-dashboard
```

---

*Last updated: 2026-08-18 | Branch: feat/issue-6-dashboard*
