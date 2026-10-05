from fastapi import APIRouter
from app.session_manager import session_manager
from app.config import settings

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


@router.get("/sessions", tags=["Monitoring"])
async def get_active_sessions():
    """Returns a list of all active streaming sessions and their statistics."""
    active_sessions = session_manager.get_active_sessions()
    return {
        "count": len(active_sessions),
        "sessions": active_sessions
    }


@router.post("/sessions", tags=["Monitoring"])
async def create_session():
    """Create a new moderation session."""
    import uuid
    import time
    session_id = f"session_{uuid.uuid4().hex[:8]}"
    session = session_manager.create_session(session_id)
    return {
        "id": session_id,
        "session_id": session_id,
        "status": "active",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bytes_received": 0,
        "chunks_produced": 0,
    }


@router.get("/sessions/{session_id}", tags=["Monitoring"])
async def get_session_detail(session_id: str):
    """Retrieve statistics for a specific session."""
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
async def end_session(session_id: str):
    """End an active moderation session."""
    session_manager.remove_session(session_id)
    return {
        "success": True,
        "message": f"Session {session_id} ended."
    }

