# S.H.I.E.L.D. Backend

FastAPI backend for **S.H.I.E.L.D. (Smart Harmful Interaction Evaluation and Live Detection)**.

It receives 16 kHz 16-bit mono PCM over WebSockets, chunks it (500 ms windows, 250 ms
step), filters silence with VAD, and runs the moderation pipeline per session:
SER (ONNX) → Whisper ASR → DistilBERT toxicity (ONNX) → decision engine. Decisions
go back to the native shell (`chunk_decision`) and the dashboard (`moderation_event`)
and are persisted with SQLAlchemy (SQLite by default).

**First-time setup** (venv, `scripts/fetch_models.sh`, `.env`, running the app) is
in the root [README → Getting Started](../README.md#getting-started-clean-checkout).
Pipeline details: [`PIPELINE_MAP.md`](../PIPELINE_MAP.md) and
[`.superpowers/context/architecture.md`](../.superpowers/context/architecture.md).

---

## Layout

```text
backend/
├── app/            FastAPI entrypoint (main.py)
├── config/         settings.py (env settings), pipeline_config.py (thresholds and weights)
├── models/         decision.py (ModerationDecision), tables.py (SQLAlchemy), session.py,
│                   crud.py, retention.py
├── views/          request/response schemas and WebSocket payloads, one module per API area
├── controllers/    REST and WebSocket endpoints: auth, analytics, history, sessions,
│                   health, moderation, status, websocket
├── services/       chunker, VAD, audio buffer, per-session inference worker, session
│                   manager, upload decoding, WebSocket DB writes, analytics loader
├── pipeline/       moderation pipeline, SER / ASR / toxicity adapters, decision engine,
│                   factory (builds the real or mock runtime, reports /health readiness)
├── auth/           JWT, password hashing, roles, login rate limiting
├── utils/          logger.py, audio_level.py
├── evaluation/     offline latency / intercept evaluation scripts
├── alembic/        migrations (PostgreSQL); SQLite tables are created at startup
├── docs/           retention_and_auth_policy.md
├── tests/          pytest suite
├── requirements.txt       pinned runtime dependencies
└── requirements-dev.txt   tests, training and notebook extras
```

---

## Running

```bash
cd backend
cp .env.example .env            # then set JWT_SECRET_KEY / AUTH_SECRET_TOKEN
HF_HUB_OFFLINE=1 venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`GET /health` reports whether each model loaded (`"ready": true`) and the decision
settings in effect (`pipeline.config`). Swagger UI is at
`/docs`. Set `PIPELINE_MODE=mock` to run with deterministic mock models.

## Configuration

All settings are environment variables (or `backend/.env`), defined in
[`config/settings.py`](config/settings.py) and documented in [`.env.example`](.env.example).
The ones most often changed:

| Variable | Default | Purpose |
|----------|---------|---------|
| `DEBUG` | `false` | Allows the built-in default secrets (development only) |
| `JWT_SECRET_KEY`, `AUTH_SECRET_TOKEN` | — | Required outside `DEBUG` |
| `DATABASE_URL` | `sqlite+aiosqlite:///./shield.db` | SQLite file or PostgreSQL URL |
| `PIPELINE_MODE` | `real` | `real` models or `mock` |
| `WHISPER_MODEL_SIZE` | `tiny` | Whisper model |
| `SHIELD_MODELS_CACHE_DIR` | `<repo>/models_cache` | Offline model cache from `scripts/fetch_models.sh` |
| `LOG_TRANSCRIPTS` | `false` | Also log transcript text at DEBUG (INFO logs only length + hash) |
| `TRANSCRIPT_RETENTION_DAYS` | unset (off) | Blank stored transcripts older than N days |
| `CORS_ORIGINS` | Vite + Tauri origins | Allowed browser origins |

Models: the SER and toxicity ONNX files come from Git LFS; the Whisper weights and
the DistilBERT tokenizer are read from the model cache when present and downloaded
on first use otherwise. With the cache filled, `HF_HUB_OFFLINE=1` keeps the backend
fully offline.

Privacy and auth rules (roles, retention, what is stored, what is logged):
[`docs/retention_and_auth_policy.md`](docs/retention_and_auth_policy.md).

## API overview

| Area | Endpoints |
|------|-----------|
| Health | `GET /health`, `GET /status` (public) |
| Auth | `POST /auth/register`, `/auth/login`, `/auth/refresh` |
| Live sessions | `POST /sessions`, `GET /sessions`, `GET`/`DELETE /sessions/{id}` |
| Streaming | `WS /ws/audio/{session_id}?token=<JWT>` (binary PCM frames with a `seq` header), `WS /ws` (dashboard events) |
| Moderation | `POST /moderation/audio`, `GET /moderation/{session_id}`, `POST /sessions/{id}/analyze` (file upload) |
| History | `GET /history/sessions`, `GET`/`DELETE /history/sessions/{id}`, `GET /history/sessions/{id}/decisions` |
| Analytics | `/analytics/…` (summaries, trends, FP/FN review, bias) |

Request/response schemas are in the OpenAPI docs (`/docs`); WebSocket message types
are described in [`PIPELINE_MAP.md`](../PIPELINE_MAP.md).

## Tests

```bash
cd backend
PYTHONPATH=..:. venv/bin/python -m pytest -q
```

`tests/conftest.py` forces `PIPELINE_MODE=mock`, `DEBUG=true` and a throwaway SQLite
database. Tests needing real model weights skip when they are absent;
`SHIELD_REAL_MODEL_TESTS=1` runs the fully real smoke test.

## Maintenance

```bash
# Blank transcripts older than TRANSCRIPT_RETENTION_DAYS (also runs at startup)
PYTHONPATH=..:. venv/bin/python -m models.retention

# PostgreSQL schema migrations
venv/bin/alembic upgrade head
```
