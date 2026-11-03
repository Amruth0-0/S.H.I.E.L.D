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
| `frontend/src/services/api.service.ts` | `healthApi.check()` | `GET` | `/health` | `backend/controllers/health.py` |
| `frontend/src/services/api.service.ts` | `sessionApi.list()` | `GET` | `/sessions` | `backend/controllers/status.py` |
| `frontend/src/services/api.service.ts` | `sessionApi.create()` | `POST` | `/sessions` | `backend/controllers/status.py` |
| `frontend/src/services/api.service.ts` | `sessionApi.get(id)` | `GET` | `/sessions/:id` | `backend/controllers/status.py` |
| `frontend/src/services/api.service.ts` | `sessionApi.end(id)` | `DELETE` | `/sessions/:id` | `backend/controllers/status.py` |
| `frontend/src/services/api.service.ts` | `eventsApi.list(sessionId)` | `GET` | `/sessions/:id/events` | `backend/controllers/sessions.py` |
| `frontend/src/services/api.service.ts` | `moderationApi.uploadFile()` | `POST` raw body (`Content-Type` = file type) | `/sessions/:id/analyze` | `backend/controllers/sessions.py` |
| `frontend/src/services/api.service.ts` | `moderationApi.analyzeText()` | `POST` JSON | `/sessions/:id/analyze-text` | `backend/controllers/sessions.py` |
| `frontend/src/services/analytics.service.ts` | `getActionTotals()` / `getDailyTrends()` / `getSessionSummary()` (via `useAnalytics`) | `GET` | `/analytics/trends/totals`, `/analytics/trends/daily`, `/analytics/sessions/summary` | `backend/controllers/analytics.py` |
| `frontend/src/services/history.service.ts` | `listHistorySessions()` … | `GET` / `DELETE` | `/history/sessions[/:id[/decisions]]` | `backend/controllers/history.py` |

All of these except `/health` require `Authorization: Bearer <access token>`.

### Backend REST Response Shapes

**`GET /sessions/:id/events`** → `backend/controllers/sessions.py` — `ModerationEvent[]` (same shape as the
`moderation_event` payload in §4), oldest first; `?limit=` (default 500, max 2000). Owner or admin, else 404.

**`POST /sessions/:id/analyze`** → `backend/controllers/sessions.py` — body is the file itself
(`audio/wav`, `audio/flac`, `audio/mpeg`, … any rate/channels; or raw 16 kHz mono s16le as
`application/octet-stream`), ≤ 25 MB and ≤ 120 s. Runs the live chunk path (500 ms / 250 ms → VAD →
SER → utterance segmenter → ASR → hallucination guard → toxicity → decision engine) and persists triggered decisions. The session
is created (owned by the caller) if missing; another user's session → 404; undecodable → 415;
too large → 413; models not loaded → 503.
```json
{
  "sessionId": "upload-…", "eventId": "42", "transcript": "…",
  "emotion": {"emotion": "angry", "confidence": 0.9, "timestamp": "…"},
  "toxicity": {"label": "toxic", "confidence": 0.9, "timestamp": "…", "isToxic": true, "score": 0.9},
  "severity": "mute", "action": "mute", "reason": "Toxic language detected: …",
  "events": [ /* ModerationEvent[] */ ],
  "chunksAnalyzed": 11, "speechChunks": 11, "durationSec": 3.0
}
```
Summary fields describe the most severe decision; with no decision, `eventId` is `""`, action
`allow`, and `emotion` is the peak SER result.

**`POST /sessions/:id/analyze-text`** → `{"text": "..."}` (1–5000 chars); same response shape with one
event. Fusion is P(toxic) (no audio); safe text → `allow`, otherwise the decision-engine tiers.

**`GET /health`** → `backend/controllers/health.py`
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
      "asr":      { "loaded": true, "implementation": "FasterWhisperASRService", "mock": false, "detail": "faster-whisper-base.en int8 (local cache)", "error": null },
      "toxicity": { "loaded": true, "implementation": "RealToxicityInference", "mock": false, "detail": "toxicity_model_int8.onnx", "error": null }
    }
  },
  "counters": { "speech_chunks": 120, "asr_invocations": 9, "asr_per_speech_chunk": 0.075, "...": 0 }
}
```
`status` is `"degraded"` when any model failed to load. `GET /health/ready` returns 200 / 503 for readiness probes.

**`GET /status`** → `backend/controllers/status.py`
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

**`GET /sessions`** → `backend/controllers/status.py`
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
backend/controllers/websocket.py                     ← WebSocket endpoint handler
backend/services/audio_buffer.py                  ← Rolling PCM buffer
backend/services/chunk_processor.py              ← 500ms/250ms chunk extractor
backend/services/vad.py                           ← Voice Activity Detection
backend/services/session_manager.py              ← Session lifecycle & auth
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
| Sample Rate | `16000 Hz` | `backend/config/settings.py -> SAMPLE_RATE` |
| Channels | `1` (Mono) | `backend/config/settings.py -> CHANNELS` |
| Bit Depth | `16-bit PCM` | `backend/config/settings.py -> SAMPLE_WIDTH = 2` |
| Chunk Window | `500 ms` | `backend/config/settings.py -> CHUNK_DURATION_MS` |
| Chunk Overlap | `250 ms` | `backend/config/settings.py -> CHUNK_OVERLAP_MS` |
| Chunk Size (bytes) | `16,000 bytes` | `config.chunk_bytes = 16000*0.5*2` |
| Step (bytes) | `8,000 bytes` | `config.step_bytes = chunk - overlap` |

---

## 4. Inference Pipeline WebSocket Messages

`moderation_event` is emitted by `backend/services/inference_worker.py` for every decision on the
ASR path (SER triggered); its `id` is the persisted Decision row id. `processing_status` is emitted
by the same worker whenever its stage changes. If the moderation models are
not loaded, `/ws/audio/{id}` sends `{"type": "error", "payload": {"code": "models_unavailable", ...}}`
and closes with code 1011.

### `moderation_event` (Backend -> Frontend)
```json
{
  "type": "moderation_event",
  "payload": {
    "id": "42",
    "sessionId": "session-abc",
    "timestamp": "2026-10-08T12:00:00+00:00",
    "emotion": { "emotion": "angry", "confidence": 0.91, "timestamp": "..." },
    "toxicity": { "label": "toxic", "confidence": 0.78, "timestamp": "...", "isToxic": true, "score": 0.78 },
    "transcript": "You're the worst player I've ever seen.",
    "severity": "mute",
    "action": "mute",
    "reason": "Toxic language detected: emotion='angry' (0.91), toxicity='toxic' (0.78), fusion=0.83. Muting.",
    "fusionScore": 0.832,
    "latencyMs": 145,
    "chunkId": "session-abc_000012",
    "startSec": 2.75,
    "endSec": 3.25
  }
}
```

Decision engine actions (`backend/pipeline/decision_engine.py`): a toxic or offensive label never
yields `allow`. Toxic-tier labels mute at fusion ≥ `PIPELINE_FUSION_MUTE_THRESHOLD` (0.70), mask at
≥ `PIPELINE_FUSION_MASK_THRESHOLD` (0.55), else warn; `offensive` masks or warns; a safe transcript
with triggered emotion warns. Two recall options (D16): `PIPELINE_TOXIC_MASK_IGNORES_EMOTION`
(off) masks every `toxic` label, and `PIPELINE_ASR_FALLBACK` (`idle` by default, D19) transcribes
untriggered utterances when no ASR call is waiting, whose
non-`allow` decisions are emitted with the same contract. See `.superpowers/context/inference-pipeline.md` Step 8.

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

**Emitted stages:** `emotion_detection` → `transcription` → `toxicity_analysis` → `decision` → `idle`
(only on change; `transcription`…`decision` only when the ASR segmenter closes a window that contains a SER-triggered chunk;
`idle` once the worker queue is empty). `capturing` is used by the frontend demo mode only.
**Defined in:** `frontend/src/types/index.ts -> ProcessingStage`, consumed by `useProcessingStatus`

---

## 5. Full Source Path Reference

### Backend
```
backend/
├── app/
│   └── main.py                 <- FastAPI app entry, CORS, router registration
├── config/
│   ├── settings.py             <- All settings (Pydantic BaseSettings)
│   └── pipeline_config.py      <- Thresholds and weights (reads settings)
├── models/
│   ├── decision.py             <- ModerationDecision record
│   ├── tables.py               <- SQLAlchemy tables
│   ├── session.py              <- Async engine, get_db, init_db
│   ├── crud.py                 <- Database reads and writes
│   └── retention.py            <- Transcript retention
├── views/
│   ├── auth.py, analytics.py, history.py, moderation.py, sessions.py <- Request/response schemas
│   └── moderation_events.py    <- ModerationEvent / processing_status serialisation
├── controllers/
│   ├── auth.py                 <- /auth/…
│   ├── analytics.py            <- /analytics/…
│   ├── history.py              <- /history/sessions…
│   ├── sessions.py             <- /sessions/{id}/events, /analyze, /analyze-text
│   ├── health.py               <- GET /health
│   ├── moderation.py           <- POST /moderation/audio, GET /moderation/{id}
│   ├── status.py               <- GET /status, GET/POST /sessions, GET/DELETE /sessions/{id}
│   └── websocket.py            <- WS endpoint /ws/audio/{session_id}
├── services/
│   ├── audio_buffer.py         <- RollingAudioBuffer (PCM accumulation)
│   ├── chunk_processor.py      <- AudioChunker (500ms/250ms extractor)
│   ├── vad.py                  <- VoiceActivityDetector per session (WebRTC; adaptive RMS fallback, D21)
│   ├── inference_worker.py     <- Per-session queue + run_inference_job (SER → ASR segmenter → pipeline)
│   ├── session_manager.py      <- SessionManager (auth, lifecycle, metrics)
│   ├── audio_file.py           <- Upload decoding to 16 kHz mono PCM
│   ├── session_store.py        <- WebSocket session/decision DB writes
│   └── analytics_bridge.py     <- Loads shield_analytics, runs it off the event loop
├── pipeline/                   <- SER / ASR / toxicity services, decision engine, factory
├── auth/                       <- JWT, passwords, roles, login rate limiting
├── utils/                      <- logger.py, audio_level.py
├── tests/
│   └── test_streaming.py       <- Pytest: health, chunker, VAD, WS streaming
├── requirements.txt            <- Pinned runtime dependencies
├── requirements-dev.txt        <- Tests, training and notebook extras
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
│   ├── analytics.service.ts    <- /analytics/* wrappers (totals, daily trend, session summary)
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
│   ├── useModerationEvents.ts  <- Accumulates moderation_event messages (+ addEvents for REST results)
│   ├── useAnalytics.ts         <- Loads /analytics/* for AnalyticsPage, 30 s refresh
│   ├── useProcessingStatus.ts  <- Listens to processing_status messages
│   ├── useSessions.ts          <- REST session CRUD
│   ├── useFileUpload.ts        <- Audio file upload with progress (POST /sessions/:id/analyze)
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
│   ├── AnalyticsPage.tsx       <- Route: /analytics (persisted /analytics/* + live feed charts)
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

When you add the SER / Whisper / Toxicity models to `backend/pipeline/`, follow this wiring:

### Step 1 — Create the inference module
```
backend/pipeline/inference/
├── __init__.py
├── ser_model.py          <- SER: input PCM bytes -> emotion + confidence
├── asr_model.py          <- ASR: input PCM bytes -> transcript string
├── toxicity_model.py     <- Toxicity: input text -> label + confidence
└── decision_engine.py    <- Input (emotion, toxicity) -> severity + action
```

### Step 2 — Plug into `backend/controllers/websocket.py`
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

`main` holds reviewed code only. Work happens on short-lived branches named
`feat/…`, `fix/…`, `docs/…`, `perf/…` or `ci/…`, each with at most two commits,
merged by pull request once CI is green (merge commit or rebase-merge, never
squash). See `.superpowers/context/development-workflow.md`.

---

*Last updated: 2026-10-10*
