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

```text
              +------------------------------------+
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

Communication follows a one-way pipeline.

```text
Native Shell (system audio capture)
    │
    ▼
Frontend
    │
    ▼
FastAPI API / WebSocket
    │
    ▼
Audio Processing
    │
    ▼
Speech Emotion Recognition
    │
    ▼
Whisper
    │
    ▼
Toxicity Classification
    │
    ▼
Decision Engine
    │
    ▼
Frontend Dashboard
```

No module should directly bypass another layer.

---

# Backend Architecture

The backend follows a layered architecture.

```text
API Routes
      │
      ▼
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

### Routes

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
    pipeline_config.py      — All tunable thresholds and weights (reads from Settings)
    ser_service.py          — SERInference ABC + MockSERInference + RealSERInference stub
    asr_service.py          — ASRService ABC + MockASRService + WhisperASRService
    toxicity_service.py     — ToxicityInference ABC + MockToxicityInference + Real stub
    decision_engine.py      — Fusion score + rule table + audit log emission
    moderation_pipeline.py  — Orchestrator (SER → ASR → Toxicity → Decision)
```

Mock-to-real model swap:

All three ML services share a common ABC interface.  Injecting the real
implementation into `ModerationPipeline` replaces the mock with zero
orchestration code changes:

```python
# Mock (development)
pipeline = ModerationPipeline(
    ser=MockSERInference(),
    asr=MockASRService(),
    toxicity=MockToxicityInference(),
)

# Real (after Issue #2)
pipeline = ModerationPipeline(
    ser=RealSERInference(model_path="..."),
    asr=WhisperASRService(model_size="tiny"),
    toxicity=RealToxicityInference(model_path="..."),
)
```

---

### Persistence Module (Phase 2)

The `backend/db/` package implements the relational persistence layer added in Phase 2.

Directory layout:

```text
backend/db/
    __init__.py
    models.py       — SQLAlchemy 2.x ORM models (User, Session, AudioSegment, Decision, AuditLogEntry)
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
    routes.py       — POST /auth/register, POST /auth/login, POST /auth/refresh
```

Token strategy:

- Access token: 60-minute lifetime, used to authenticate all API calls.
- Refresh token: 7-day lifetime, used to obtain a new access token.
- Both signed with HS256 using `JWT_SECRET_KEY` from application settings.
- WebSocket connections accept the access token as `?token=` query parameter, extending the Phase 1 static-secret pattern.
- Legacy `AUTH_SECRET_TOKEN` static secret remains supported for backwards compatibility.

See `backend/docs/retention_and_auth_policy.md` for the full auth scope decision and data retention policy.

---

### History Query Module (Phase 2)

The `backend/history/` package exposes the retrieval API consumed by the analytics dashboard.

Directory layout:

```text
backend/history/
    __init__.py
    routes.py       — GET/DELETE /history/sessions and /history/sessions/{id}/decisions
```

Endpoints:

```http
GET    /history/sessions                         — Paginated session list
GET    /history/sessions/{session_id}            — Session metadata
GET    /history/sessions/{session_id}/decisions  — Paginated decisions
DELETE /history/sessions/{session_id}            — Purge session (cascade)
```

All endpoints require a valid JWT Bearer token. Pagination uses `limit` / `offset` query parameters.

---

### Analytics API Module (Phase 2)

The `backend/analytics/` package exposes the aggregation and evaluation pipeline via REST endpoints consumed by the dashboard and the research reporting workflow.

Directory layout:

```text
backend/analytics/
    __init__.py
    routes.py       — GET /analytics/trends/* and /analytics/fp-fn/* and /analytics/bias/*
```

Endpoints:

```http
GET    /analytics/trends/daily           — Daily decision counts by action type
GET    /analytics/trends/weekly          — Weekly decision counts by action type
GET    /analytics/trends/totals          — Aggregate action distribution
GET    /analytics/sessions/summary       — Per-session average scores and action distribution
GET    /analytics/fp-fn/rates            — FP/FN rates from reviewed decisions
POST   /analytics/fp-fn/reviews          — Submit a human review for a decision
GET    /analytics/bias/report            — Dialect-based disparity evaluation
GET    /analytics/bias/annotated         — Decisions annotated with dialect proxy scores
```

Analytics routes delegate heavy computation to the `shield_analytics` package via
`asyncio.run_in_executor` so the FastAPI event loop is never blocked.

All endpoints require a valid JWT Bearer token (consistent with history routes).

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
