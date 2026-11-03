# Retention & Authentication Policy

This document records the key design decisions for S.H.I.E.L.D.'s persistent storage and authentication layer (Phase 2, Issue #5).

---

## 1. Authentication Scope Decision

**Decision: Multi-user JWT-based authentication.**

### Rationale

S.H.I.E.L.D. supports multiple user accounts so that research teams can maintain separate moderation histories. Each account has its own session history, and the history API is scoped by `user_id`.

Local development works with zero configuration only in `DEBUG=true` mode. Outside DEBUG the server refuses to start while `JWT_SECRET_KEY` or `AUTH_SECRET_TOKEN` are left at their built-in defaults (see §1.3). Copy `backend/.env.example` to `backend/.env` and fill in real secrets.

### Implementation

| Aspect | Detail |
|--------|--------|
| Token type | JWT (HS256) via PyJWT |
| Access token lifetime | 60 minutes (configurable via `ACCESS_TOKEN_EXPIRE_MINUTES`) |
| Refresh token lifetime | 7 days (configurable via `REFRESH_TOKEN_EXPIRE_DAYS`) |
| Password storage | bcrypt hash (cost factor 12) — plain text never stored |
| WebSocket auth | JWT access token as `?token=` query parameter on `/ws` and `/ws/audio/{session_id}`. The legacy static `AUTH_SECRET_TOKEN` is accepted only with `DEBUG=true` **and** `ALLOW_STATIC_WS_TOKEN=true` (dev-only, default off) and creates unowned sessions |
| Endpoints | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh` |
| Login lockout | 5 failed logins per username within 5 min (20 per client IP) → HTTP 429 with `Retry-After` for 5 min. In-memory, per process |

### 1.1 Roles and ownership

Every session row stores the `user_id` of its creator (`POST /sessions`, the WebSocket handshake, or `POST /moderation/audio`).

| Role | How assigned | Read sessions / decisions | Delete session, submit FP/FN review | Corpus-wide analytics |
|------|--------------|---------------------------|-------------------------------------|-----------------------|
| `user` | Default for `POST /auth/register` | Own only | Own only | No |
| `moderator` | Operator updates `users.role` | Own only | Any session | `fp-fn/rates`, `bias/report` |
| `admin` | Operator updates `users.role` | All | Any session | All, including `bias/annotated` (raw transcripts) |

- A session the caller may not access is answered with **404**, so its existence is not revealed. A non-admin passing another user's `user_id` filter gets **403**.
- Sessions with no owner (`user_id` NULL — created before ownership was enforced, by the dev-only static secret, or after their user was deleted) are visible to admins only.
- FP/FN reviews record the caller's username as `reviewer`; the request's `reviewer` field is ignored.
- Roles are read from the access token, so a role change takes effect at the next login / token refresh (≤ 60 min).
- Accounts registered before this change kept the old default role `moderator`. Demote them if they should not delete other users' sessions:

  ```sql
  UPDATE users SET role = 'user' WHERE role = 'moderator';
  UPDATE users SET role = 'admin' WHERE username = '<operator>';
  ```

### 1.2 Session ids and WebSocket rules

- Preferred flow: `POST /sessions` → server-issued id `session_<32 hex>` owned by the caller → connect `/ws/audio/{id}?token=<access token>`.
- A client-chosen id (`[A-Za-z0-9_-]{1,128}`) is still accepted when unused and becomes owned by the caller.
- The handshake is rejected (policy violation, before accept) when the token is invalid, the id is already live on another connection, or its DB row belongs to a different user. The DB row is created/verified before the connection is accepted.
- Binary frames over `MAX_WS_FRAME_BYTES` (64 KiB) close the socket with 1009; odd-length (non-16-bit) frames close it with 1003.

### 1.3 Secret key management and startup checks

Generate secrets and put them in `backend/.env` (git-ignored):

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

At startup the server fails unless `DEBUG=true` when:

- `JWT_SECRET_KEY` is the default (`shield_jwt_secret_key_change_in_production`) or shorter than 32 characters;
- `AUTH_SECRET_TOKEN` is the default (`shield_secret`);
- `ALLOW_STATIC_WS_TOKEN=true` (dev-only flag);
- `CORS_ORIGINS` contains `"*"` (checked even in DEBUG, because credentials are allowed).

`CORS_ORIGINS` is an explicit allow-list (default: Vite dev server and Tauri origins). The frontend holds no secrets: `VITE_*` variables are public, and `frontend/.env` is no longer tracked (`frontend/.env.example` is the template).

### 1.4 Request size limits

| Limit | Default | Behaviour |
|-------|---------|-----------|
| `MAX_REQUEST_BODY_BYTES` | 2 MiB | HTTP requests with a larger `Content-Length` → 413 |
| `MAX_AUDIO_SECONDS` | 30 s | Each base64 audio field on `/moderation/audio` (≈1.28 MB base64) → 422 when exceeded |
| PCM alignment | — | Decoded audio must have an even byte length → 422 |
| `MAX_WS_FRAME_BYTES` | 64 KiB | WebSocket binary frame → close 1009 |

---

## 2. Data Retention Policy

**Decision: Derived scores are kept until the user deletes them; transcripts can expire (`TRANSCRIPT_RETENTION_DAYS`, default off).**

### Rationale

Phase 2 analytics (Issue #10) and the historical dashboard (Issue #11) require access to the full session history across multiple moderation runs, so scores, labels and actions have no TTL. Transcripts are different: they are the only stored field that records *what a speaker said*, and analytics over time does not need them. Deployments can therefore give transcripts a TTL without losing any history or metrics.

### Policy

| Scope | Retention |
|-------|-----------|
| Moderation decisions (scores, labels, action, latencies) | Kept until the user deletes the session |
| Transcript text (`decisions.transcript` and the copy in the decision's audit payload) | `TRANSCRIPT_RETENTION_DAYS` days, then blanked; kept until deletion when unset (default) |
| Audit log entries | Kept until the session is deleted (cascade) |
| Audio segment metadata (VAD timing/speech ratio) | Kept until the session is deleted |
| Raw PCM audio bytes | **Not stored** (see §3) |
| User accounts | Until manually deleted by an administrator |

### Transcript retention (TTL)

Set `TRANSCRIPT_RETENTION_DAYS=<N>` (integer ≥ 1) in `backend/.env`. Transcripts of decisions created more than *N* days ago are replaced with an empty string — in the `decisions` row and in the `transcript` field of its `moderation_decision` audit payload. Everything else in the row stays.

The purge (`models/retention.py`) runs:

- at every server startup, before models load (logged as `[Retention] … blanked: X decision(s), Y audit entr(y/ies)`);
- on demand, e.g. from a cron job on a long-running machine:

  ```bash
  cd backend && PYTHONPATH=..:. venv/bin/python -m models.retention
  ```

Code can call `purge_expired_transcripts(db, retention_days)` directly; it is idempotent and the caller commits.

Blanked transcripts appear as `""` in the history, session and analytics APIs. The purge is irreversible.

### Transcripts in logs

Server logs never contain transcript text at INFO level. The pipeline's per-decision line logs only the transcript's length and a 12-character SHA-256 prefix (`ASR=(17 chars, sha256=…)`), which is enough to match a log line to a stored decision. `LOG_TRANSCRIPTS=true` additionally logs the text at DEBUG level and lowers the backend logger to DEBUG; use it only for local debugging.

> Known gap: `WhisperASRService` (`pipeline/asr_service.py`) still logs the first 60 transcript characters at INFO in its own completion line. It is tracked separately and will move to the same summary.

### User-initiated purge

Users can delete their own session history at any time (moderators and admins can delete any session) via:

```http
DELETE /history/sessions/{session_id}
```

This permanently removes the session row and cascade-deletes all associated decisions, audit log entries, and audio segment metadata records. This operation is irreversible.

---

## 3. Raw Audio Storage Decision

**Decision: Raw PCM audio bytes are NOT stored in the database.**

### Rationale

| Concern | Detail |
|---------|--------|
| Privacy | Raw audio captures the full voice of speakers, including bystanders. Storing it without explicit consent creates legal risk under GDPR and similar regulations. |
| Disk usage | A 60-minute session at 16kHz 16-bit mono = ~115 MB of raw PCM. Storing all sessions indefinitely would exhaust local storage rapidly. |
| Research needs | The research paper requires analysis of decision patterns (emotion confidence, toxicity scores, fusion values, action taken) — not raw audio replay. Derived scores are sufficient. |
| Compliance | Storing derived scores rather than raw audio is the privacy-preserving default recommended by academic ethics boards for voice data research. |

### What IS stored

Every moderation decision persists the following derived data:

- Emotion label and confidence score
- Transcript (text output from Whisper ASR) — subject to `TRANSCRIPT_RETENTION_DAYS` (§2)
- Toxicity label and confidence score
- Fusion score and final action
- Latency breakdown (SER / ASR / Toxicity / total)
- Timestamp and session ID
- Audio segment VAD metadata: chunk ID, start/end timestamps, speech ratio

### What is NOT stored

- Raw PCM bytes (the audio waveform itself)
- Speaker identity or biometric voice fingerprints
- IP addresses or client connection metadata

---

## 4. Database Technology Decisions

| Choice | Rationale |
|--------|-----------|
| SQLite (default) | Zero-config, file-based, requires no external process. Ideal for single-machine local desktop deployment. |
| PostgreSQL (cloud) | Set `DATABASE_URL=postgresql+asyncpg://...` for cloud/hosted deployment. Same codebase, same models, same migrations. |
| SQLAlchemy 2.x AsyncSession | Non-blocking DB writes — pipeline decision writes never block the real-time WebSocket audio stream. |
| aiosqlite driver | Required for SQLAlchemy async mode with SQLite. |
| asyncpg driver | Required for SQLAlchemy async mode with PostgreSQL. |
| Alembic | Schema migrations for production PostgreSQL deployments. For SQLite local mode, `init_db()` auto-creates tables on first run. |

---

## 5. API Endpoints Summary

### Authentication

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/auth/register` | Register a new user account |
| POST | `/auth/login` | Authenticate and receive access + refresh tokens |
| POST | `/auth/refresh` | Exchange refresh token for new access token |

### Session History

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/history/sessions` | Paginated list of the caller's sessions (`limit`, `offset`; `user_id` filter for admins) |
| GET | `/history/sessions/{session_id}` | Session metadata and stream statistics |
| GET | `/history/sessions/{session_id}/decisions` | Paginated moderation decisions for a session |
| DELETE | `/history/sessions/{session_id}` | Permanently purge session and all associated records (owner, moderator, admin) |

All history endpoints require a valid JWT Bearer token in the `Authorization` header and apply the ownership rules in §1.1.

### Sessions and Moderation

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/sessions` | Caller's live streaming sessions (admins: all) |
| POST | `/sessions` | Issue a new session id owned by the caller (201) |
| GET | `/sessions/{session_id}` | Live stats for a readable session |
| DELETE | `/sessions/{session_id}` | End a live session (owner, moderator, admin) |
| POST | `/moderation/audio` | Moderate a PCM segment into one of the caller's sessions |
| GET | `/moderation/{session_id}` | Last decision for a readable session |

All require a JWT Bearer token (401 otherwise). `/health` and `/status` stay public.
