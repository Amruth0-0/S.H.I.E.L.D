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
