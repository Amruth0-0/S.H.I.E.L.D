"""
history/routes.py
─────────────────
Query API for moderation session history and per-session decision detail.

Endpoints
─────────
  GET    /history/sessions                       Paginated list of sessions.
  GET    /history/sessions/{session_id}          Session metadata and stats.
  GET    /history/sessions/{session_id}/decisions Paginated moderation decisions.
  DELETE /history/sessions/{session_id}          Purge a session and all its data.

Design
──────
- All endpoints are authenticated via JWT Bearer token.
- Ownership (auth/permissions.py): non-admin callers only see their own
  sessions; another user's session is reported as 404. Admins see all.
  DELETE is allowed for the owner, moderators and admins.
- Pagination uses `limit` / `offset` query parameters (default limit=20, max=100).
- DELETE cascades through decisions → audit_log → audio_segments via the ORM
  cascade rules defined in db/models.py.
- These routes are the data source for the analytics dashboard (Issue #10/11).
"""

from __future__ import annotations

from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db
from db import crud
from auth.jwt_handler import get_current_user
from auth.permissions import can_modify_session, can_read_session, scoped_user_id, user_id_of

router = APIRouter(prefix="/history", tags=["History"])


# ── Response schemas ──────────────────────────────────────────────────────────

class SessionSummary(BaseModel):
    session_id: str
    user_id: Optional[int]
    created_at: str
    ended_at: Optional[str]
    bytes_received: int
    chunks_produced: int
    speech_chunks: int
    dropped_chunks: int
    is_active: bool


class PaginatedSessionsResponse(BaseModel):
    success: bool = True
    total: int
    limit: int
    offset: int
    sessions: List[SessionSummary]


class SessionDetailResponse(BaseModel):
    success: bool = True
    session: SessionSummary


class DecisionSummary(BaseModel):
    id: int
    session_id: str
    action: str
    reason: str
    fusion_score: float
    emotion: str
    emotion_confidence: float
    ser_triggered: bool
    transcript: str
    asr_success: bool
    asr_fallback: bool
    toxicity_label: str
    toxicity_confidence: float
    ser_latency_ms: float
    asr_latency_ms: float
    toxicity_latency_ms: float
    total_latency_ms: float
    timestamp: float
    created_at: str


class PaginatedDecisionsResponse(BaseModel):
    success: bool = True
    session_id: str
    total: int
    limit: int
    offset: int
    decisions: List[DecisionSummary]


class DeleteResponse(BaseModel):
    success: bool = True
    message: str


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _get_session_or_404(db: AsyncSession, session_id: str, claims: dict, *, modify: bool = False):
    """Load a session the caller may access; 404 if missing or not permitted (hides existence)."""
    session = await crud.get_session_record(db, session_id)
    allowed = can_modify_session if modify else can_read_session
    if session is None or not allowed(claims, session.user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return session


def _fmt_dt(dt) -> str:
    """Format a datetime or None as ISO string."""
    if dt is None:
        return ""
    return dt.isoformat()


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get(
    "/sessions",
    response_model=PaginatedSessionsResponse,
    summary="List moderation sessions",
    description=(
        "Retrieve a paginated list of the caller's moderation sessions "
        "(admins: all sessions, optionally filtered by user_id). Ordered by most recent first."
    ),
    responses={
        200: {"description": "Paginated session list returned."},
        401: {"description": "Unauthorized."},
        403: {"description": "Non-admin requested another user's sessions."},
    },
)
async def list_sessions(
    user_id: Optional[int] = Query(None, description="Filter sessions by user ID (admin only for other users)."),
    limit: int = Query(20, ge=1, le=100, description="Maximum sessions to return."),
    offset: int = Query(0, ge=0, description="Pagination offset."),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> PaginatedSessionsResponse:
    """Return paginated list of moderation sessions."""
    user_id = scoped_user_id(current_user, user_id)
    sessions, total = await crud.list_sessions(db, user_id=user_id, limit=limit, offset=offset)
    return PaginatedSessionsResponse(
        total=total,
        limit=limit,
        offset=offset,
        sessions=[
            SessionSummary(
                session_id=s.session_id,
                user_id=s.user_id,
                created_at=_fmt_dt(s.created_at),
                ended_at=_fmt_dt(s.ended_at) or None,
                bytes_received=s.bytes_received,
                chunks_produced=s.chunks_produced,
                speech_chunks=s.speech_chunks,
                dropped_chunks=s.dropped_chunks,
                is_active=s.is_active,
            )
            for s in sessions
        ],
    )


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetailResponse,
    summary="Get session metadata",
    description="Retrieve full metadata and stream statistics for a specific session.",
    responses={
        200: {"description": "Session detail returned."},
        401: {"description": "Unauthorized."},
        404: {"description": "Session not found."},
    },
)
async def get_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> SessionDetailResponse:
    """Return session metadata for the given session_id."""
    session = await _get_session_or_404(db, session_id, current_user)
    return SessionDetailResponse(
        session=SessionSummary(
            session_id=session.session_id,
            user_id=session.user_id,
            created_at=_fmt_dt(session.created_at),
            ended_at=_fmt_dt(session.ended_at) or None,
            bytes_received=session.bytes_received,
            chunks_produced=session.chunks_produced,
            speech_chunks=session.speech_chunks,
            dropped_chunks=session.dropped_chunks,
            is_active=session.is_active,
        )
    )


@router.get(
    "/sessions/{session_id}/decisions",
    response_model=PaginatedDecisionsResponse,
    summary="List moderation decisions for a session",
    description=(
        "Retrieve paginated moderation decisions for a specific session. "
        "Ordered by most recent first."
    ),
    responses={
        200: {"description": "Paginated decisions returned."},
        401: {"description": "Unauthorized."},
        404: {"description": "Session not found."},
    },
)
async def list_decisions(
    session_id: str,
    limit: int = Query(50, ge=1, le=200, description="Maximum decisions to return."),
    offset: int = Query(0, ge=0, description="Pagination offset."),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> PaginatedDecisionsResponse:
    """Return paginated decisions for a session."""
    await _get_session_or_404(db, session_id, current_user)

    decisions, total = await crud.list_decisions_for_session(
        db, session_id, limit=limit, offset=offset
    )

    return PaginatedDecisionsResponse(
        session_id=session_id,
        total=total,
        limit=limit,
        offset=offset,
        decisions=[
            DecisionSummary(
                id=d.id,
                session_id=d.session_id,
                action=d.action,
                reason=d.reason,
                fusion_score=d.fusion_score,
                emotion=d.emotion,
                emotion_confidence=d.emotion_confidence,
                ser_triggered=d.ser_triggered,
                transcript=d.transcript,
                asr_success=d.asr_success,
                asr_fallback=d.asr_fallback,
                toxicity_label=d.toxicity_label,
                toxicity_confidence=d.toxicity_confidence,
                ser_latency_ms=d.ser_latency_ms,
                asr_latency_ms=d.asr_latency_ms,
                toxicity_latency_ms=d.toxicity_latency_ms,
                total_latency_ms=d.total_latency_ms,
                timestamp=d.timestamp,
                created_at=_fmt_dt(d.created_at),
            )
            for d in decisions
        ],
    )


@router.delete(
    "/sessions/{session_id}",
    response_model=DeleteResponse,
    summary="Delete a session and all associated data",
    description=(
        "Permanently delete a moderation session and all its decisions, "
        "audit log entries, and audio segment records. "
        "This operation is irreversible. Retention policy: user-initiated purge only. "
        "Allowed for the session owner, moderators and admins."
    ),
    responses={
        200: {"description": "Session deleted."},
        401: {"description": "Unauthorized."},
        404: {"description": "Session not found."},
    },
)
async def delete_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> DeleteResponse:
    """Permanently purge a session and all its associated records."""
    await _get_session_or_404(db, session_id, current_user, modify=True)
    deleted = await crud.delete_session_record(db, session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    # Recorded without session_id: the session's own audit rows were just purged.
    await crud.create_audit_entry(
        db,
        event_type="session_deleted",
        payload={"session_id": session_id, "deleted_by": user_id_of(current_user)},
    )
    return DeleteResponse(message=f"Session '{session_id}' and all associated records have been permanently deleted.")
