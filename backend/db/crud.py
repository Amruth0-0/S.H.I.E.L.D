"""
db/crud.py
──────────
Async CRUD operations for all persistence models in S.H.I.E.L.D.

Design
──────
All functions accept an AsyncSession as their first argument, injected by
FastAPI's get_db() dependency. Functions are kept thin — pure data access
with no business logic. Callers own transaction boundaries.

The transactional helper `persist_moderation_event` atomically writes a
Decision row and its corresponding AuditLogEntry in a single DB transaction,
so no partial writes occur on crash.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional, List

from sqlalchemy import select, update, delete, func as sql_func
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import User, Session, AudioSegment, Decision, AuditLogEntry
from pipeline.decision_engine import ModerationDecision


# ── Users ──────────────────────────────────────────────────────────────────────

async def create_user(
    db: AsyncSession,
    *,
    username: str,
    hashed_password: str,
    role: str = "moderator",
) -> User:
    """Insert a new user row and return the persisted instance."""
    user = User(username=username, hashed_password=hashed_password, role=role)
    db.add(user)
    await db.flush()  # get auto-generated id before commit
    await db.refresh(user)
    return user


async def get_user_by_username(db: AsyncSession, username: str) -> Optional[User]:
    result = await db.execute(select(User).where(User.username == username))
    return result.scalars().first()


async def get_user_by_id(db: AsyncSession, user_id: int) -> Optional[User]:
    result = await db.execute(select(User).where(User.id == user_id))
    return result.scalars().first()


# ── Sessions ──────────────────────────────────────────────────────────────────

async def create_session_record(
    db: AsyncSession,
    *,
    session_id: str,
    user_id: Optional[int] = None,
) -> Session:
    """Create a new session record in the database."""
    session = Session(session_id=session_id, user_id=user_id)
    db.add(session)
    await db.flush()
    await db.refresh(session)
    return session


async def get_session_record(db: AsyncSession, session_id: str) -> Optional[Session]:
    result = await db.execute(select(Session).where(Session.session_id == session_id))
    return result.scalars().first()


async def list_sessions(
    db: AsyncSession,
    *,
    user_id: Optional[int] = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[List[Session], int]:
    """
    Return paginated sessions and total count.

    Args:
        user_id: When provided, filters sessions to that user only.
        limit:   Maximum rows to return.
        offset:  Row offset for pagination.

    Returns:
        (sessions_list, total_count)
    """
    stmt = select(Session)
    count_stmt = select(sql_func.count()).select_from(Session)
    if user_id is not None:
        stmt = stmt.where(Session.user_id == user_id)
        count_stmt = count_stmt.where(Session.user_id == user_id)

    total_result = await db.execute(count_stmt)
    total = total_result.scalar_one()

    stmt = stmt.order_by(Session.created_at.desc()).limit(limit).offset(offset)
    result = await db.execute(stmt)
    sessions = list(result.scalars().all())
    return sessions, total


async def update_session_stats(
    db: AsyncSession,
    *,
    session_id: str,
    bytes_received: int,
    chunks_produced: int,
    speech_chunks: int,
    dropped_chunks: int,
    is_active: bool = True,
    ended_at: Optional[datetime] = None,
) -> None:
    """Update aggregated stream statistics for a session."""
    values: dict = {
        "bytes_received": bytes_received,
        "chunks_produced": chunks_produced,
        "speech_chunks": speech_chunks,
        "dropped_chunks": dropped_chunks,
        "is_active": is_active,
    }
    if ended_at is not None:
        values["ended_at"] = ended_at

    await db.execute(
        update(Session).where(Session.session_id == session_id).values(**values)
    )


async def close_session_record(db: AsyncSession, session_id: str) -> None:
    """Mark a session as inactive and record ended_at timestamp."""
    await db.execute(
        update(Session)
        .where(Session.session_id == session_id)
        .values(is_active=False, ended_at=datetime.now(timezone.utc))
    )


async def delete_session_record(db: AsyncSession, session_id: str) -> bool:
    """
    Delete a session and all associated records (cascade).

    Returns True if the session existed and was deleted, False otherwise.
    """
    result = await db.execute(
        delete(Session).where(Session.session_id == session_id)
    )
    return result.rowcount > 0


# ── Audio Segments ────────────────────────────────────────────────────────────

async def create_audio_segment(
    db: AsyncSession,
    *,
    session_id: str,
    chunk_id: str,
    start_ms: int,
    end_ms: int,
    is_speech: bool,
    speech_ratio: float,
) -> AudioSegment:
    """Persist per-chunk VAD metadata for a session."""
    segment = AudioSegment(
        session_id=session_id,
        chunk_id=chunk_id,
        start_ms=start_ms,
        end_ms=end_ms,
        is_speech=is_speech,
        speech_ratio=speech_ratio,
    )
    db.add(segment)
    await db.flush()
    await db.refresh(segment)
    return segment


# ── Decisions ─────────────────────────────────────────────────────────────────

async def create_decision_record(
    db: AsyncSession,
    decision: ModerationDecision,
) -> Decision:
    """Persist a ModerationDecision dataclass as a Decision row."""
    row = Decision(
        session_id=decision.session_id,
        action=decision.action,
        reason=decision.reason,
        fusion_score=decision.fusion_score,
        emotion=decision.emotion,
        emotion_confidence=decision.emotion_confidence,
        ser_triggered=decision.ser_triggered,
        transcript=decision.transcript,
        asr_success=decision.asr_success,
        asr_fallback=decision.asr_fallback,
        toxicity_label=decision.toxicity_label,
        toxicity_confidence=decision.toxicity_confidence,
        ser_latency_ms=decision.ser_latency_ms,
        asr_latency_ms=decision.asr_latency_ms,
        toxicity_latency_ms=decision.toxicity_latency_ms,
        total_latency_ms=decision.total_latency_ms,
        timestamp=decision.timestamp,
        start_chunk_idx=decision.start_chunk_idx,
        end_chunk_idx=decision.end_chunk_idx,
    )
    db.add(row)
    await db.flush()
    await db.refresh(row)
    return row


async def get_decision_by_id(db: AsyncSession, decision_id: int) -> Optional[Decision]:
    result = await db.execute(select(Decision).where(Decision.id == decision_id))
    return result.scalars().first()


async def get_last_decision_for_session(
    db: AsyncSession, session_id: str
) -> Optional[Decision]:
    """Return the most recent Decision for a session."""
    result = await db.execute(
        select(Decision)
        .where(Decision.session_id == session_id)
        .order_by(Decision.created_at.desc())
        .limit(1)
    )
    return result.scalars().first()


async def list_decisions_for_session(
    db: AsyncSession,
    session_id: str,
    *,
    limit: int = 50,
    offset: int = 0,
) -> tuple[List[Decision], int]:
    """Return paginated decisions for a session."""
    count_result = await db.execute(
        select(sql_func.count()).select_from(Decision).where(Decision.session_id == session_id)
    )
    total = count_result.scalar_one()

    result = await db.execute(
        select(Decision)
        .where(Decision.session_id == session_id)
        .order_by(Decision.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(result.scalars().all()), total


async def list_session_decisions_chronological(
    db: AsyncSession,
    session_id: str,
    *,
    limit: int = 500,
) -> List[Decision]:
    """Return a session's decisions oldest-first (timeline order), capped at ``limit``."""
    result = await db.execute(
        select(Decision)
        .where(Decision.session_id == session_id)
        .order_by(Decision.timestamp.asc(), Decision.id.asc())
        .limit(limit)
    )
    return list(result.scalars().all())


# ── Audit Log ─────────────────────────────────────────────────────────────────

async def create_audit_entry(
    db: AsyncSession,
    *,
    event_type: str,
    session_id: Optional[str] = None,
    decision_id: Optional[int] = None,
    payload: dict,
) -> AuditLogEntry:
    """Append a structured audit log entry."""
    entry = AuditLogEntry(
        session_id=session_id,
        decision_id=decision_id,
        event_type=event_type,
        payload_json=json.dumps(payload),
    )
    db.add(entry)
    await db.flush()
    await db.refresh(entry)
    return entry


# ── Transactional helpers ─────────────────────────────────────────────────────

async def persist_moderation_event(
    db: AsyncSession,
    decision: ModerationDecision,
) -> tuple[Decision, AuditLogEntry]:
    """
    Atomically persist a ModerationDecision and its AuditLogEntry.

    Both rows are written inside the caller's transaction, so either both
    succeed or neither survives a crash (transactional integrity guarantee).

    Returns:
        (Decision, AuditLogEntry) — the persisted rows.
    """
    decision_row = await create_decision_record(db, decision)

    audit_payload = {
        "action": decision.action,
        "reason": decision.reason,
        "fusion_score": decision.fusion_score,
        "emotion": decision.emotion,
        "emotion_confidence": decision.emotion_confidence,
        "ser_triggered": decision.ser_triggered,
        "transcript": decision.transcript,
        "asr_success": decision.asr_success,
        "asr_fallback": decision.asr_fallback,
        "toxicity_label": decision.toxicity_label,
        "toxicity_confidence": decision.toxicity_confidence,
        "ser_latency_ms": decision.ser_latency_ms,
        "asr_latency_ms": decision.asr_latency_ms,
        "toxicity_latency_ms": decision.toxicity_latency_ms,
        "total_latency_ms": decision.total_latency_ms,
        "timestamp": decision.timestamp,
        "start_chunk_idx": decision.start_chunk_idx,
        "end_chunk_idx": decision.end_chunk_idx,
    }
    audit_row = await create_audit_entry(
        db,
        event_type="moderation_decision",
        session_id=decision.session_id,
        decision_id=decision_row.id,
        payload=audit_payload,
    )
    return decision_row, audit_row
