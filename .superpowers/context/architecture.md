# System Architecture

This document describes the overall architecture of **S.H.I.E.L.D. (Smart Harmful Interaction Evaluation and Live Detection)**.

The project follows a modular architecture where each major component has a single responsibility and communicates through clearly defined interfaces.

---

# Architecture Principles

The architecture is designed around the following principles:

- Modular components
- Loose coupling
- Clear separation of concerns
- Real-time processing
- Scalability
- Testability
- AI-first development

Each component should be independently replaceable without requiring major changes to the rest of the system.

---

# High-Level Architecture

```mermaid
flowchart LR
    subgraph Shell["Native Shell (Tauri, Rust)"]
        CAP["cpal capture<br/>250 ms frames, seq"] --> DB["DelayBuffer<br/>(3.0 s hold)"]
        DB --> OUT["Playback / virtual sink<br/>(allow · beep · silence)"]
    end
    subgraph Web["React dashboard (webview)"]
        FR["[uint32 LE seq][PCM] framer"]
        BR["chunkDecisionBridge"]
        UI["Live view, history, analytics"]
    end
    subgraph API["FastAPI backend"]
        WS["WS /ws/audio/{session_id}"]
        WK["Per-session inference worker"]
        REST["REST: auth, sessions, events, analytics"]
        DBS[("SQLite: decisions, audit log")]
    end
    CAP -- "IPC audio_chunk" --> FR --> WS --> WK
    WK -- "chunk_decision" --> BR -- "IPC apply_decision" --> DB
    WK -- "moderation_event, transcript, processing_status" --> UI
    WK --> DBS
    UI <--> REST <--> DBS
```

The webview relays audio and decisions; it never decides anything itself. The
`seq` index contract that ties a decision to buffered audio is described in
`delay-buffer-intercept.md`.

------------------------------------+
              |     Native Shell (Tauri, Rust)      |
              |  - Overlay window                   |
              |  - System audio capture (loopback)  |
              |  - React Dashboard (embedded)        |
              +------------------+-------------------+
                                 |
                                 |
                           WebSocket/API
                                 |
                                 ▼
+---------------------------------------------------------+
|                    FastAPI Backend                      |
|---------------------------------------------------------|
| Authentication                                          |
| Session Management                                      |
| WebSocket Server                                        |
| Decision Engine                                         |
| Streaming Controller                                    |
+-------------+----------------+--------------------------+
              |                |
              |                |
              ▼                ▼
      Speech Emotion      Speech-to-Text
       Recognition          (Whisper)
              |                |
              +--------+-------+
                       |
                       ▼
             Toxicity Classification
                       |
                       ▼
               Decision Engine
                       |
                       ▼
          Moderation Result & Alerts
                       |
                       ▼
               React Dashboard
```

---

# Major Modules

The repository consists of four primary modules.

## Frontend

Responsible for user interaction and visualization. Runs inside the native shell rather than a browser tab.

Responsibilities:

- Authentication
- Dashboard
- Live moderation view
- Session monitoring
- Alert visualization
- Analytics
- WebSocket communication

The frontend should never perform machine learning inference.

The frontend should never perform raw audio capture directly — that responsibility now belongs to the Native Shell module.

---

## Native Shell

Responsible for packaging the frontend as a standalone application and providing OS-level capabilities a browser cannot offer.

Responsibilities:

- Application window and always-on-top overlay lifecycle
- System audio capture (loopback), independent of the user's microphone
- Native permissions handling (mic + system audio, per OS)
- IPC bridge to the embedded React frontend
- Packaging, installer, and auto-update

The native shell should not contain business logic or moderation decisions — captured audio is forwarded to the backend unchanged, in the same chunk format the pipeline already expects.

---

## Native Shell (Tauri)

Provides a native desktop wrapper around the React frontend and owns raw audio capture.

Responsibilities:

- Wrap the React app in a native OS window (Tauri)
- Capture microphone audio at the OS level
- Capture system-audio loopback (virtual audio driver)
- Emit captured PCM chunks to the frontend via Tauri IPC events (`audio_chunk`)
- Manage audio device permissions via OS APIs
- Expose Tauri IPC commands to the frontend:
  - `request_audio_permission(source)` → permission state
  - `start_audio_capture(source)` / `stop_audio_capture()`
  - `get_audio_devices()` → device list
- Provide overlay window mode (always-on-top, compact size)

The Native Shell does NOT:

- Perform ML inference
- Send audio directly to the backend (the frontend WebSocket layer owns this)
- Contain business logic

The frontend communicates with the Native Shell exclusively through the `nativeAudioBridge` service
(`frontend/src/services/nativeAudioBridge.ts`), which provides a typed abstraction and graceful
browser-dev fallback when `window.__TAURI__` is absent.

See: `context/frontend-native-bridge.md` for the full IPC contract.

---

## Backend

Acts as the orchestration layer.

Responsibilities:

- REST APIs
- Authentication
- WebSocket server
- Audio streaming
- Session management
- Calling ML models
- Decision Engine
- Returning moderation events

The backend does not train models.

---

## Machine Learning

Responsible for all inference and training.

Responsibilities:

- Audio preprocessing
- Feature extraction
- SER inference
- Whisper transcription
- Toxicity prediction
- Model evaluation
- Training pipelines

ML modules should not contain API logic.

---

# Module Responsibilities

## Frontend owns

- UI
- State management
- Visualization
- Notifications
- User interactions

Should NOT own

- Business logic
- ML inference
- Authentication validation
- Database operations
- Raw/system audio capture (owned by Native Shell)

---

## Native Shell owns

- Application window and overlay
- System audio loopback capture
- Native OS permissions
- Packaging and distribution

Should NOT own

- UI rendering logic (delegates to embedded React frontend)
- Business logic
- ML inference

---

## Backend owns

- APIs
- Authentication
- Streaming
- Session lifecycle
- Decision engine
- Business logic

Should NOT own

- React components
- Model training
- Dataset preparation

---

## ML owns

- Models
- Feature engineering
- Evaluation
- Training
- Inference

Should NOT own

- API routes
- Database access
- UI rendering

---

# Communication Flow

Communication follows a one-way pipeline per WebSocket session
(`backend/services/inference_worker.py`, `backend/pipeline/moderation_pipeline.py`).

```mermaid
flowchart TD
    F["250 ms frames"] --> C["AudioChunker<br/>500 ms chunks, 250 ms hop"]
    C --> V{"VAD: speech?"}
    V -- no --> S["Segmenter.on_silence<br/>(closes an utterance after 0.5 s)"]
    V -- yes --> SER["SER: wav2vec2 ONNX int8<br/>1.5 s window, trigger = P(angry|disgust|fearful) ≥ 0.50"]
    SER -- "not triggered" --> AL["allow (fast path, latency log only)"]
    SER --> SEG["Utterance segmenter<br/>end on 0.5 s silence, 4 s max, 0.5 s overlap"]
    S --> SEG
    SEG -- "utterance with ≥ 1 triggered chunk" --> ASR["Whisper base.en (faster-whisper, int8)<br/>en, greedy, no previous-text conditioning"]
    SEG -. "untriggered utterance<br/>(PIPELINE_ASR_FALLBACK: always / idle)" .-> ASR
    ASR --> G{"Hallucination guard"}
    G -- rejected --> E["empty transcript: no toxicity call"]
    G -- ok --> TOX["Toxicity: DistilBERT ONNX int8<br/>toxic ≥ 0.70, offensive ≥ 0.50"]
    TOX --> DE["Decision engine<br/>fusion = 0.4·emotion + 0.6·toxicity<br/>(optional: toxic ⇒ at least mask)"]
    E --> DE
    DE --> CD["chunk_decision → shell (allow / warn / mask / mute)"]
    DE --> ME["moderation_event → dashboard, persisted"]
```

Utterances in which no chunk triggered SER reach Whisper only through the
calm-speech fallback (dotted edge, `PIPELINE_ASR_FALLBACK`, `idle` by default since
D19), which transcribes them when no ASR call is waiting; skipping them is where
the compute savings come from. The toxicity-first rule
(`PIPELINE_TOXIC_MASK_IGNORES_EMOTION`, off by default) masks a confident `toxic`
label whatever the emotion (`decisions.md` D16).

No module should directly bypass another layer.

---

# Backend Architecture

The backend follows an MVC layout with a service layer.

| Layer | Folder | Holds |
|-------|--------|-------|
| Config | `config/` | `settings.py`, `pipeline_config.py` |
| Model | `models/` | `ModerationDecision` record, database tables, session, CRUD, retention |
| View | `views/` | Request/response schemas and WebSocket payloads |
| Controller | `controllers/` | REST and WebSocket endpoints |
| Service | `services/`, `pipeline/`, `auth/` | Streaming, moderation pipeline, auth helpers |
| Utils | `utils/` | Logger, audio level |

`app/main.py` only builds the FastAPI app. WebSocket database writes live in
`services/session_store.py` and the shield_analytics loader in
`services/analytics_bridge.py`. Known gap: some endpoint functions
(`websocket_audio_endpoint`, `analyze_audio`) still orchestrate work directly.

```text
Controllers
      │
      ▼
Services
      │
      ▼
ML Interface
      │
      ▼
Decision Engine
```

### Controllers

Responsible only for:

- Receiving requests
- Validation
- Returning responses

---

### Services

Responsible for:

- Business logic
- Session management
- Audio pipeline
- Calling ML modules

---

### Decision Engine

Responsible for combining multiple model outputs into a final moderation decision.

The decision engine should remain independent of individual ML models.

---

### Pipeline Module

The `backend/pipeline/` package contains the moderation pipeline implementation.

Directory layout:

```text
backend/pipeline/
    __init__.py
    ser_service.py          — SERInference ABC + MockSERInference + RealSERInference (SER v2 adapter)
    asr_service.py          — ASRService ABC + MockASRService + WhisperASRService
    asr_guard.py            — Hallucination guard on Whisper output (repeats, compression, log-prob, no-speech)
    toxicity_service.py     — ToxicityInference ABC + MockToxicityInference + RealToxicityInference
    decision_engine.py      — Fusion score + label-tier rules (configurable mute/mask bands) + audit log
    moderation_pipeline.py  — Orchestrator (SER → ASR → guard → Toxicity → Decision)
    factory.py              — Builds the process-wide pipeline from Settings; per-model load status
    latency_logger.py       — [LATENCY] JSON record per decision
```

Tunable thresholds and weights are in `backend/config/pipeline_config.py` (reads from Settings).

Pipeline wiring (`pipeline/factory.py`):

All three ML services share a common ABC interface, so the orchestrator never
changes between mock and real wiring.  The default pipeline is built once per
process by `get_pipeline_runtime()` (eagerly from the app lifespan, lazily
otherwise) according to `PIPELINE_MODE`:

| `PIPELINE_MODE` | SER | ASR | Toxicity |
|-----------------|-----|-----|----------|
| `real` (default) | `RealSERInference` → `shield_models` SER v2 | `WhisperASRService` (eagerly loaded) | `RealToxicityInference` → `shield_models` DistilBERT ONNX |
| `mock` (explicit opt-in only) | `MockSERInference` | `MockASRService` | `MockToxicityInference` |

The real adapters run the synchronous `shield_models` engines in a shared
`ThreadPoolExecutor` (`PIPELINE_INFERENCE_THREADS`) so the event loop never
blocks.  `ModerationPipeline` has no implicit defaults — every service is
injected.

Failure mode: a model that fails to load is recorded in
`PipelineRuntime.models[stage]` with its error and the runtime is not
ready.  There is no silent fallback to mocks.  While not ready:

- `GET /health` returns `status: "degraded"` with per-model `loaded/error`;
  `GET /health/ready` returns 503.
- Both always include `pipeline.config`, the effective decision settings
  (`factory.engine_config`; keys in inference-pipeline.md → *Model loading*).
- `/ws/audio/{session_id}` sends `{"type": "error", "payload": {"code": "models_unavailable", ...}}`
  and closes with 1011 — audio is never accepted unmoderated.
- `POST /moderation/audio` returns 503.

```python
from pipeline.factory import get_pipeline_runtime_async

runtime = await get_pipeline_runtime_async()
if runtime.ready:
    decision = await runtime.pipeline.process(pcm, session_id)
```

---

### Live WebSocket Moderation

`controllers/websocket.py` keeps the receive loop free of inference.  Each speech
chunk (after VAD) becomes an `InferenceJob` on a bounded per-session queue
drained by a `SessionInferenceWorker` (`services/inference_worker.py`); a pause of
`PIPELINE_UTTERANCE_END_SILENCE_SECONDS` is enqueued as one non-speech marker
(`submit_silence`) so the worker sees utterance ends in stream order:

```text
receive loop ─► chunker ─► VAD ─► submit(job) ─► asyncio.Queue(PIPELINE_INFERENCE_QUEUE_SIZE)
                                      │                     │
                          full → drop oldest      older than PIPELINE_STALE_CHUNK_SECONDS → drop
                                                            │
                                         SER ─► not triggered → allow (latency log only)
                                          │
                                          └─► segmenter: open utterance (any chunk triggered?
                                                 or PIPELINE_ASR_FALLBACK admits it: always / idle)
                                                 │ closed by silence marker / max length / idle flush
                                                 ▼
                                   ASR (whole utterance) ─► hallucination guard ─► toxicity ─► decision
                                                                                                │
                                       crud.persist_moderation_event ◄───────────────────┤
                                       latency_logger.record ◄───────────────────────────┤
                                       {"type": "chunk_decision"} ─► shell intercept ◄──┤
                                       {"type": "moderation_event"} ─► dashboard ◄───────┤
                                       {"type": "transcript"} ─► live transcript ◄───────┘
```

- The ASR context (`max(PIPELINE_ASR_WINDOW_SECONDS,
  PIPELINE_UTTERANCE_MAX_SECONDS)`) is cut from
  `RollingAudioBuffer.recent_audio()` at enqueue time, ending at the chunk.
- ASR windows (`PIPELINE_ASR_SEGMENTATION`): `utterance` (default,
  `UtteranceSegmenter`) transcribes each utterance that contains a
  SER-triggered chunk once, when VAD silence ends it or at
  `PIPELINE_UTTERANCE_MAX_SECONDS` (the next window overlaps the cut by
  `PIPELINE_UTTERANCE_OVERLAP_SECONDS`); `debounce` (legacy, `AsrDebouncer`)
  cuts non-overlapping windows of `PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS`.  The
  decision range ends at the window's last speech chunk and covers all
  transcribed audio (`asr_window_range`).  See *Utterance Windows* in
  `inference-pipeline.md`.
- Hallucination guard (`pipeline/asr_guard.py`): degenerate Whisper output
  (word repeats, compression ratio, low avg log-prob, high no-speech prob) is
  logged and treated as an empty transcript, so it never reaches toxicity.
- Only ASR-path decisions are persisted and emitted (calm-speech fallback
  decisions only when not `allow`); fast-path allows are recorded in the
  latency log only.
- Every transcribed window, clean or not, is also sent as a `transcript`
  message for the Console's live transcript (D22). Clean fallback lines are
  not persisted unless `PERSIST_CLEAN_TRANSCRIPTS`; `PIPELINE_TRANSCRIBE_ALL`
  transcribes every utterance (fallback `always`).
- `PIPELINE_PARTIAL_ASR` (D23) also transcribes an utterance while it is still
  open, when the worker is idle; a masked or muted partial is sent at once as
  a `chunk_decision` with `"partial": true`, and the final decision never
  falls below it.
- Pending jobs are discarded when the client disconnects, but an in-flight
  decision write always completes: the worker persists in a shielded task and
  the endpoint's cleanup (worker stop, final session stats) uses shielded,
  bounded waits, so a disconnect can neither split a decision/audit
  transaction nor hang the endpoint (`tests/test_ws_disconnect.py`).
- `DELETE /sessions/{session_id}` stops the active WebSocket with a normal
  close (1000) and waits for the same worker and session cleanup. A session
  that never opened a socket is closed directly in the database.
- Stage changes are sent as `processing_status` (`emotion_detection` →
  `transcription` → `toxicity_analysis` → `decision` → `idle`), deduplicated.
- `run_inference_job` (SER → segmenter → pipeline) and `run_asr_request`
  are shared with `POST /sessions/{id}/analyze`, which replays uploaded audio
  through the same chunker/VAD/segmenter path (flushing the last utterance
  when the upload ends).
- Counters (`speech_chunks`, `ser_invocations`, `asr_invocations`,
  `asr_debounced`, `asr_fallback_invocations`, `asr_fallback_skipped`,
  `utterances`, `transcripts_emitted`, `asr_partial_invocations`,
  `asr_partial_skipped`, `partial_decisions_emitted`, `inference_dropped_overflow`,
  `inference_dropped_stale`, `decisions_emitted`) are kept per session and cumulatively, exposed via
  `GET /status` (`metrics.pipeline_counters`) and `GET /health` (`counters`).
  `asr_per_speech_chunk` measures the compute saved by SER gating.

---

### Persistence Module (Phase 2)

The `backend/models/` package implements the relational persistence layer added in Phase 2.

Directory layout:

```text
backend/models/
    __init__.py
    tables.py       — SQLAlchemy 2.x ORM models (User, Session, AudioSegment, Decision, AuditLogEntry)
    session.py      — Async engine, AsyncSessionLocal factory, get_db() FastAPI dependency, init_db()
    crud.py         — All async CRUD operations and persist_moderation_event() transactional helper
```

Key design properties:

- Uses SQLAlchemy 2.x `AsyncSession` so DB writes never block the real-time WebSocket audio pipeline.
- Default driver: `aiosqlite` (SQLite, zero-config desktop mode).
- Cloud driver: `asyncpg` (PostgreSQL, set `DATABASE_URL` env var).
- Cascade deletes: deleting a Session row removes all its decisions, audit entries, and audio segments atomically.
- PRAGMA `foreign_keys=ON` is set per-connection for SQLite to enforce cascade behaviour.
- Raw PCM audio is NOT stored — only derived scores, transcripts, and decision metadata.
- Transcripts are never logged at INFO (length + SHA-256 prefix only; text at DEBUG with
  `LOG_TRANSCRIPTS=true`). `TRANSCRIPT_RETENTION_DAYS` (default off) blanks older transcripts in
  `decisions` and their audit payloads at startup / `python -m models.retention` (`models/retention.py`).

Migration workflow (PostgreSQL / cloud):

```bash
alembic upgrade head
```

SQLite desktop mode auto-creates tables via `init_db()` on application startup.

---

### Authentication Module (Phase 2)

The `backend/auth/` package implements JWT-based user authentication.

Directory layout:

```text
backend/auth/
    __init__.py
    password.py     — bcrypt hash_password() / verify_password()
    jwt_handler.py  — create_access_token(), create_refresh_token(), decode_token(), FastAPI dependencies
    permissions.py  — roles, require_role() dependency, session ownership rules
    rate_limit.py   — in-memory failed-login lockout (per username and client IP)
```

The endpoints `POST /auth/register`, `/auth/login` and `/auth/refresh` are in `backend/controllers/auth.py`.

Token strategy:

- Access token: 60-minute lifetime, used to authenticate all API calls.
- Refresh token: 7-day lifetime, used to obtain a new access token.
- Both signed with HS256 using `JWT_SECRET_KEY` from application settings.
- WebSocket connections (`/ws` and `/ws/audio/{session_id}`) authenticate with the access token as `?token=` query parameter.
  uvicorn would print that URL on every connect, so `utils/logger.py` (`TokenRedactionFilter`, installed by
  `app/main.py` on `uvicorn.access` and `uvicorn.error`) logs it as `token=***`.
- The legacy static `AUTH_SECRET_TOKEN` is accepted on WebSockets only when `DEBUG=true` and `ALLOW_STATIC_WS_TOKEN=true` (dev-only, off by default).

Authorization (`auth/permissions.py`):

| Role | Granted by | Reads | Delete session / FP-FN review | Corpus-wide analytics |
|------|-----------|-------|-------------------------------|-----------------------|
| `user` | self-registration | own sessions | own sessions | — |
| `moderator` | operator | own sessions | any session | FP/FN rates, bias report |
| `admin` | operator | all sessions | any session | all, incl. annotated transcripts |

Another user's session is reported as **404** (existence is not leaked); asking for another
user's data via a `user_id` filter is **403**. Every session row carries `user_id`.

Session lifecycle: `POST /sessions` issues an unguessable id owned by the caller; the client then
streams to `/ws/audio/{id}`. The WebSocket handler claims the id in `SessionManager` (one live
connection per id) and creates/verifies the DB row's owner **before** accepting. A client-chosen
unused id is still accepted and becomes owned by the caller.

Hardening:

- Every route except `/health`, `/status` and `/auth/*` requires a JWT — including `/moderation/*` and `/sessions*`.
- Startup fails (`settings.security_problems()`) when `JWT_SECRET_KEY` / `AUTH_SECRET_TOKEN` are the
  built-in defaults outside `DEBUG`, or when `CORS_ORIGINS` contains `"*"`.
- CORS uses an explicit origin list (`CORS_ORIGINS`, defaults to the Vite dev server and Tauri origins).
- Size limits: `MAX_REQUEST_BODY_BYTES` (Content-Length, 413), `MAX_AUDIO_SECONDS` per base64 audio
  field, `MAX_WS_FRAME_BYTES` per WebSocket frame (close 1009); PCM must have even length (422 / close 1003).
- `/auth/login` locks a username after `LOGIN_MAX_FAILED_ATTEMPTS` failures in
  `LOGIN_ATTEMPT_WINDOW_SECONDS` (an IP after 4x that) for `LOGIN_LOCKOUT_SECONDS` → 429 + `Retry-After`.
- Configuration template: `backend/.env.example`; frontend: `frontend/.env.example` (no secrets in `VITE_*`).

See `backend/docs/retention_and_auth_policy.md` for the full auth scope decision and data retention policy.

---

### History Query Module (Phase 2)

`backend/controllers/history.py` exposes the retrieval API consumed by the analytics dashboard;
its schemas are in `backend/views/history.py`.

Endpoints:

```http
GET    /history/sessions                         — Paginated session list
GET    /history/sessions/{session_id}            — Session metadata
GET    /history/sessions/{session_id}/decisions  — Paginated decisions
DELETE /history/sessions/{session_id}            — Purge session (cascade)
```

All endpoints require a valid JWT Bearer token and apply the ownership rules above
(non-admins only see their own sessions). Pagination uses `limit` / `offset` query parameters.

---

### Sessions API Module

`backend/controllers/sessions.py` serves per-session events and offline
analysis in the frontend's `ModerationEvent` vocabulary
(`frontend/src/services/api.service.ts`).

Upload decoding (soundfile: WAV/FLAC/MP3 → 16 kHz mono s16le; raw PCM passthrough)
is in `backend/services/audio_file.py`; schemas are in `backend/views/sessions.py`.

```http
GET    /sessions/{session_id}/events        — Persisted decisions as ModerationEvents, oldest first
POST   /sessions/{session_id}/analyze       — Raw-body audio upload → chunked pipeline → events + summary
POST   /sessions/{session_id}/analyze-text  — {"text": "..."} → toxicity + text-only decision
```

Reads follow the history rules (owner or admin, otherwise 404). Writes attach
decisions to a session owned by the caller (created on first use; another
user's session is 404). Uploads are capped at `MAX_UPLOAD_BYTES` (25 MB,
exempt from the 2 MB `MAX_REQUEST_BODY_BYTES`) and `MAX_UPLOAD_AUDIO_SECONDS`
(120 s); undecodable audio is 415; decoded audio below the 100 ms model
minimum is 422; unloaded models are 503. Session
create/list/end live in `backend/controllers/status.py` (`/sessions`).

---

### Analytics API Module (Phase 2)

`backend/controllers/analytics.py` exposes the aggregation and evaluation pipeline via REST endpoints consumed by the dashboard and the research reporting workflow; schemas are in `backend/views/analytics.py`.

Endpoints:

```http
GET    /analytics/trends/daily           — Daily decision counts by action type
GET    /analytics/trends/weekly          — Weekly decision counts by action type
GET    /analytics/trends/totals          — Aggregate action distribution
GET    /analytics/sessions/summary       — Per-session average scores and action distribution
GET    /analytics/fp-fn/rates            — FP/FN rates from reviewed decisions
POST   /analytics/fp-fn/reviews          — Submit a human review for a decision
GET    /analytics/fp-fn/reviews          — Latest review per decision in one session (?session_id=)
GET    /analytics/bias/report            — Dialect-based disparity evaluation
GET    /analytics/bias/annotated         — Decisions annotated with dialect proxy scores
```

Analytics routes delegate heavy computation to the `shield_analytics` package via
`asyncio.run_in_executor` so the FastAPI event loop is never blocked.

All endpoints require a valid JWT Bearer token (consistent with history routes).
Trends and session summaries are scoped to the caller's sessions (admins: all, optional `user_id`).
FP/FN review submission requires owning the decision's session or the moderator/admin role, and the
reviewer is recorded as the caller's username. Reading a session's reviews (`GET fp-fn/reviews`) follows
the session read rule (owner or admin), like its decisions. `fp-fn/rates` and `bias/report` require moderator/admin;
`bias/annotated` (raw transcripts) requires admin.

The Review queue and FP/FN rates both use the latest saved verdict per decision.
The original action and the reviewer's chosen action each count as either `allow`
or a flagging action. A change from `mask` to `warn` still counts as a true positive.
Older verdicts remain in the review history. The denominator includes only saved
decisions whose latest verdict can be classified, so these rates describe reviewed
decisions rather than every live utterance.

---

### Analytics Package (Phase 2)

The `shield_analytics/` package (at the repository root) implements the analytics
and reporting pipeline independently of the FastAPI runtime.

Directory layout:

```text
shield_analytics/
    aggregation/
        trend_aggregator.py     — Daily/weekly action counts with in-process cache
        session_summary.py      — Per-session average scores and action distribution
    evaluation/
        fp_fn_tracker.py        — Human-review workflow; FP/FN rate + Wilson CIs
        bias_evaluation.py      — Dialect proxy + AAVE/SAE disparity metrics
    reporting/
        report_generator.py     — Composes all sub-modules into AnalyticsReport
        export.py               — CSV, PNG/SVG figure, and Markdown report export
    notebooks/
        bias_analysis_runner.py — CLI/notebook runner for standalone bias analysis
```

Key design properties:

- Uses synchronous SQLAlchemy (`create_engine`) for pandas `read_sql` compatibility
  and notebook use — no async dependency.
- The `decision_reviews` table is created lazily by `FPFNTracker` on first use;
  no migration is required.
- Dialect proxy is text-only (no external model); it measures dialect features,
  not speaker demographics.
- All bias metrics are explicitly labelled as "dialect-based" throughout the code,
  API responses, and Markdown report output.
- Inconclusive results (insufficient partition size, no reviews) are reported
  honestly rather than suppressed.

---

# Machine Learning Architecture

```text
Incoming Audio
      │
      ▼
Preprocessing
      │
      ▼
Feature Extraction
      │
      ▼
SER Model
      │
      ▼
Whisper
      │
      ▼
Text Cleaning
      │
      ▼
Toxicity Model
      │
      ▼
Decision Engine
```

Each model should be replaceable without affecting downstream components.

Production inference wrappers live in `shield_models/inference/`:

| Module | Responsibility |
|--------|----------------|
| `artifacts.py` | Package-relative `EXPORTED_DIR`, LFS-pointer detection, `ModelUnavailableError` |
| `ser_inference.py` | SER v2: raw 16 kHz audio → single-file `ser_w2v_full_int8.onnx` (fp32 `ser_w2v_full.onnx` fallback; wav2vec2-base layer 3 + pooling + normalisation + MLP inside) → temperature-scaled softmax; emotion-aware trigger. `PIPELINE_SER_MODEL` picks the head: `binary` (default, `ser_w2v_binary_full_int8.onnx`, two outputs, trigger on P(aggressive) with the threshold and window from its metadata, D24), `whole` (the file above) or `short` (crop-trained `ser_w2v_short_full_int8.onnx`, D17). No Hugging Face download. |
| `toxicity_inference.py` | DistilBERT toxicity ONNX (`toxicity_spoken_int8.onnx`, or `toxicity_model_int8.onnx` with `variant="jigsaw"`) → P(toxic) |

Artifact paths resolve relative to the package, never the CWD.  Missing
weights, Git LFS pointer files, or missing dependencies raise
`ModelUnavailableError` at construction — the wrappers have no mock mode.

---

# Frontend Architecture

The frontend should be organized by features rather than pages.

Example:

```text
src/

components/
pages/
hooks/
services/
contexts/
types/
utils/
assets/
```

In MVC terms: `services/` and `types/` are the model layer, `pages/` and `components/` the
views, and `hooks/` and `context/` the controllers. Pure helpers live in `utils/`.

Business logic should remain inside hooks or services.

Components should remain presentational whenever possible.

---

# Data Flow

Every moderation event follows the same lifecycle.

```text
Microphone / System Audio (Native Shell loopback capture)

↓

WebSocket

↓

FastAPI

↓

Audio Processing

↓

SER

↓

Whisper

↓

Toxicity Detection

↓

Decision Engine

↓

Dashboard Update

↓

Moderator Action
```

---

# Error Handling

Each layer should handle only its own errors.

Frontend

- UI errors
- Connection issues

Backend

- Authentication
- Validation
- Streaming failures

ML

- Model loading
- Inference failures
- Invalid audio

Model loading failures are reported, not hidden: `ModelUnavailableError`
from `shield_models` is captured per stage by `pipeline/factory.py` and
surfaced through `GET /health`.

Errors should never expose internal implementation details.

---

# Scalability Considerations

The architecture should support:

- Multiple concurrent sessions
- Independent model upgrades
- Horizontal backend scaling
- Separate model servers
- GPU inference
- Cloud deployment

Avoid introducing unnecessary coupling between services.

---

# Future Architecture

As the project grows, the ML inference layer may be extracted into independent services.

Example:

```text
Frontend

↓

API Gateway

↓

FastAPI

↓

SER Service

↓

Whisper Service

↓

Toxicity Service

↓

Decision Engine

↓

Dashboard
```

The current architecture should be written with this future transition in mind.

---

# Design Rules

Always follow these principles when adding new features.

- One responsibility per module.
- Avoid circular dependencies.
- Keep interfaces stable.
- Prefer composition over duplication.
- Keep ML independent of backend.
- Keep frontend independent of inference.
- Document architectural changes.

---

# Related Documents

- project.md
- inference-pipeline.md
- repository.md
- coding-standards.md
- development-workflow.md
