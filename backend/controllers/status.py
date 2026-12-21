import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from services.session_manager import session_manager
from config.settings import settings
from auth.jwt_handler import get_current_user
from auth.permissions import can_modify_session, can_read_session, is_admin, user_id_of
from models import crud
from models.session import get_db

router = APIRouter()


@router.get("/status", tags=["Monitoring"])
async def get_system_status():
    """System status and aggregated streaming performance metrics."""
    metrics = session_manager.get_metrics()
    return {
        "status": "operational",
        "service": settings.PROJECT_NAME,
        "audio_config": {
            "sample_rate": settings.SAMPLE_RATE,
            "channels": settings.CHANNELS,
            "chunk_duration_ms": settings.CHUNK_DURATION_MS,
            "overlap_ms": settings.CHUNK_OVERLAP_MS
        },
        "metrics": metrics
    }


def _not_found(session_id: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found.")


async def _session_owner(db: AsyncSession, session_id: str) -> tuple[bool, Optional[int]]:
    """Return (exists, owner_user_id) from the live registry or the database."""
    live = session_manager.get_session(session_id)
    if live is not None:
        return True, live.user_id
    record = await crud.get_session_record(db, session_id)
    if record is None:
        return False, None
    return True, record.user_id


@router.get("/sessions", tags=["Monitoring"])
async def get_active_sessions(current_user: dict = Depends(get_current_user)):
    """Live streaming sessions: the caller's own, or all of them for admins."""
    owner_filter = None if is_admin(current_user) else user_id_of(current_user)
    active_sessions = session_manager.get_active_sessions(user_id=owner_filter)
    return {
        "count": len(active_sessions),
        "sessions": active_sessions
    }


@router.post("/sessions", tags=["Monitoring"], status_code=status.HTTP_201_CREATED)
async def create_session(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Issue a new session id owned by the caller. Stream audio to it with
    /ws/audio/{session_id}?token=<access token>.
    """
    session_id = session_manager.new_session_id()
    user_id = user_id_of(current_user)
    await crud.create_session_record(db, session_id=session_id, user_id=user_id)
    await crud.create_audit_entry(
        db,
        event_type="session_created",
        session_id=session_id,
        payload={"session_id": session_id, "user_id": user_id},
    )
    return {
        "id": session_id,
        "session_id": session_id,
        "status": "active",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bytes_received": 0,
        "chunks_produced": 0,
    }


@router.get("/sessions/{session_id}", tags=["Monitoring"])
async def get_session_detail(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Retrieve live statistics for a session the caller may read."""
    exists, owner_id = await _session_owner(db, session_id)
    if not exists or not can_read_session(current_user, owner_id):
        raise _not_found(session_id)

    session = session_manager.get_session(session_id)
    if not session:
        return {
            "id": session_id,
            "session_id": session_id,
            "status": "inactive",
            "bytes_received": 0,
            "chunks_produced": 0,
        }
    return {
        "id": session_id,
        "session_id": session_id,
        "status": "active",
        "bytes_received": session.bytes_received,
        "chunks_produced": session.chunks_produced,
        "speech_chunks": session.speech_chunks,
        "dropped_chunks": session.dropped_chunks,
    }


@router.delete("/sessions/{session_id}", tags=["Monitoring"])
async def end_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """End a live session (owner, moderator or admin). Persisted history is kept."""
    live = session_manager.get_session(session_id)
    record = None
    if live is None:
        record = await crud.get_session_record(db, session_id)
        live = session_manager.get_session(session_id)
    owner = live or record
    if owner is None or not can_modify_session(current_user, owner.user_id):
        raise _not_found(session_id)

    if live is not None:
        # The socket owns worker shutdown and commits its final stats before
        # releasing the session ID. Do not remove it while it is still running.
        await live.end()
    elif record is not None and record.is_active:
        await crud.close_session_record(db, session_id)
        await crud.create_audit_entry(
            db,
            event_type="session_ended",
            session_id=session_id,
            payload={"session_id": session_id, "bytes_received": record.bytes_received,
                     "chunks_produced": record.chunks_produced, "speech_chunks": record.speech_chunks,
                     "dropped_chunks": record.dropped_chunks},
        )

    return {
        "success": True,
        "message": f"Session {session_id} ended."
    }
