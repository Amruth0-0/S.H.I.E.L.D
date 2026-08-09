import time
from fastapi import APIRouter
from app.config import settings

router = APIRouter()


@router.get("/health", tags=["Monitoring"])
async def get_health():
    """Health check endpoint for system uptime and readiness."""
    return {
        "status": "ok",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "timestamp": time.time()
    }
