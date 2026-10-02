# Retention & Authentication Policy

This document records the key design decisions for S.H.I.E.L.D.'s persistent storage and authentication layer (Phase 2, Issue #5).

---

## 1. Authentication Scope Decision

**Decision: Multi-user JWT-based authentication.**

### Rationale

S.H.I.E.L.D. supports multiple user accounts so that research teams can maintain separate moderation histories. Each account has its own session history, and the history API is scoped by `user_id`.

Single-user local mode still works with zero configuration — the default `JWT_SECRET_KEY` and a single registered account is sufficient for a local desktop deployment.

### Implementation

| Aspect | Detail |
|--------|--------|
| Token type | JWT (HS256) via PyJWT |
| Access token lifetime | 60 minutes (configurable via `ACCESS_TOKEN_EXPIRE_MINUTES`) |
| Refresh token lifetime | 7 days (configurable via `REFRESH_TOKEN_EXPIRE_DAYS`) |
| Password storage | bcrypt hash (cost factor 12) — plain text never stored |
| WebSocket auth | JWT access token as `?token=` query parameter (Phase 2 preferred), with fallback to legacy static `AUTH_SECRET_TOKEN` for backwards-compatibility |
| Endpoints | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh` |

### Secret key management

In production, always set `JWT_SECRET_KEY` via environment variable:

```bash
export JWT_SECRET_KEY="$(openssl rand -hex 32)"
```

The default value (`shield_jwt_secret_key_change_in_production`) is intentionally weak and must not be used in any shared or cloud environment.

---

## 2. Data Retention Policy

**Decision: Indefinite retention with user-initiated purge.**

### Rationale

Phase 2 analytics (Issue #10) and the historical dashboard (Issue #11) require access to the full session history across multiple moderation runs. Imposing a short TTL would make trend analysis and false-positive research across sessions impossible.

### Policy

| Scope | Retention |
|-------|-----------|
| Moderation decisions | Indefinite (kept until user deletes) |
| Audit log entries | Indefinite (cascade deleted with session) |
| Audio segment metadata (VAD timing/speech ratio) | Indefinite |
| Raw PCM audio bytes | **Not stored** (see below) |
| User accounts | Until manually deleted by an administrator |

### User-initiated purge

Users can delete their session history at any time via:

```http
DELETE /history/sessions/{session_id}
```

This permanently removes the session row and cascade-deletes all associated decisions, audit log entries, and audio segment metadata records. This operation is irreversible.

### Future TTL

If disk usage becomes a concern in longer deployments, a scheduled cleanup job (e.g., Celery beat) can be introduced to delete sessions older than a configurable TTL. This is a future-phase concern and no TTL is enforced in Phase 2.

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
- Transcript (text output from Whisper ASR)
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
| GET | `/history/sessions` | Paginated session list (`limit`, `offset`, `user_id` filter) |
| GET | `/history/sessions/{session_id}` | Session metadata and stream statistics |
| GET | `/history/sessions/{session_id}/decisions` | Paginated moderation decisions for a session |
| DELETE | `/history/sessions/{session_id}` | Permanently purge session and all associated records |

All history endpoints require a valid JWT Bearer token in the `Authorization` header.
