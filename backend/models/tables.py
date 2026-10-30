"""
models/tables.py
─────────────
SQLAlchemy 2.x ORM models for the S.H.I.E.L.D. persistence layer.

Schema
──────
  users        → User accounts (multi-user auth, stored credentials).
  sessions     → Moderation sessions keyed by session_id, owned by a user.
  audio_segments → Per-chunk VAD metadata for a session (no raw PCM stored).
  decisions    → Per-segment moderation decision output from the pipeline.
  audit_log    → Append-only audit trail of every moderation event.

Design decisions
────────────────
- Raw PCM audio is NOT stored — only derived scores, transcripts, timestamps,
  and decision metadata. This limits disk usage and preserves user privacy.
- Cascade deletes on session → decisions / audit_log / audio_segments ensure
  that purging a session removes all associated records atomically.
- All timestamp columns use `func.now()` server default for timezone-aware
  inserts, and Python `datetime.utcnow` as the application-side fallback.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── Base ───────────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ── Users ─────────────────────────────────────────────────────────────────────

class User(Base):
    """Registered user account."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    hashed_password: Mapped[str] = mapped_column(String(128), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="moderator")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    # Relationships
    sessions: Mapped[List["Session"]] = relationship(
        "Session", back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} username={self.username!r} role={self.role!r}>"


# ── Sessions ──────────────────────────────────────────────────────────────────

class Session(Base):
    """A moderation session — tracks lifetime metrics and links to decisions."""

    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Aggregated stream statistics (mirroring Phase 1 SessionStats)
    bytes_received: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    chunks_produced: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    speech_chunks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dropped_chunks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    # Relationships
    user: Mapped[Optional["User"]] = relationship("User", back_populates="sessions")
    audio_segments: Mapped[List["AudioSegment"]] = relationship(
        "AudioSegment", back_populates="session", cascade="all, delete-orphan"
    )
    decisions: Mapped[List["Decision"]] = relationship(
        "Decision", back_populates="session", cascade="all, delete-orphan"
    )
    audit_entries: Mapped[List["AuditLogEntry"]] = relationship(
        "AuditLogEntry", back_populates="session", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Session session_id={self.session_id!r} user_id={self.user_id} active={self.is_active}>"


# ── Audio Segments ─────────────────────────────────────────────────────────────

class AudioSegment(Base):
    """
    Per-chunk metadata from the VAD stage.
    Raw PCM bytes are NOT stored — only derived metadata (timing, speech ratio).
    """

    __tablename__ = "audio_segments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_id: Mapped[str] = mapped_column(String(64), nullable=False)
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    is_speech: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    speech_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    # Relationships
    session: Mapped["Session"] = relationship("Session", back_populates="audio_segments")

    def __repr__(self) -> str:
        return f"<AudioSegment id={self.id} session={self.session_id!r} chunk={self.chunk_id!r} speech={self.is_speech}>"


# ── Decisions ─────────────────────────────────────────────────────────────────

class Decision(Base):
    """
    Full moderation decision output from the pipeline's DecisionEngine.
    Mirrors the ModerationDecision dataclass defined in pipeline/decision_engine.py.
    """

    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True
    )

    # Decision output
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    fusion_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    start_chunk_idx: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    end_chunk_idx: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))

    # SER inputs
    emotion: Mapped[str] = mapped_column(String(64), nullable=False, default="neutral")
    emotion_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ser_triggered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # ASR inputs
    transcript: Mapped[str] = mapped_column(Text, nullable=False, default="")
    asr_success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    asr_fallback: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Toxicity inputs
    toxicity_label: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    toxicity_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Latency breakdown (milliseconds)
    ser_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    asr_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    toxicity_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Audit timestamp from the decision engine
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    # Relationships
    session: Mapped["Session"] = relationship("Session", back_populates="decisions")
    audit_entry: Mapped[Optional["AuditLogEntry"]] = relationship(
        "AuditLogEntry", back_populates="decision", uselist=False
    )

    def __repr__(self) -> str:
        return f"<Decision id={self.id} session={self.session_id!r} action={self.action!r}>"


# ── Audit Log ─────────────────────────────────────────────────────────────────

class AuditLogEntry(Base):
    """
    Append-only structured audit log entry for every moderation decision.
    Extends the structured audit log established in the decision engine (Issue #4).

    event_type values:
      - "moderation_decision"  (most common — emitted after every pipeline run)
      - "session_created"
      - "session_ended"
      - "user_registered"
      - "auth_login"
    """

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[Optional[str]] = mapped_column(
        String(128), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=True, index=True
    )
    decision_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("decisions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    # Relationships
    session: Mapped[Optional["Session"]] = relationship("Session", back_populates="audit_entries")
    decision: Mapped[Optional["Decision"]] = relationship("Decision", back_populates="audit_entry")

    def __repr__(self) -> str:
        return f"<AuditLogEntry id={self.id} event={self.event_type!r} session={self.session_id!r}>"
