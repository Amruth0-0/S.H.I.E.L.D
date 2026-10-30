import time
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from config.settings import settings
from services.session_manager import session_manager
from pipeline.factory import get_pipeline_runtime_async

router = APIRouter()


@router.get("/health", tags=["Monitoring"])
async def get_health():
    """Health check: uptime plus which moderation models are loaded.

    ``status`` is ``"ok"`` when every pipeline stage loaded and ``"degraded"``
    otherwise; ``pipeline.mode`` is ``"mock"`` when PIPELINE_MODE=mock.
    """
    runtime = await get_pipeline_runtime_async()
    return {
        "status": "ok" if runtime.ready else "degraded",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "timestamp": time.time(),
        "pipeline": runtime.describe(),
        "counters": session_manager.get_pipeline_counters(),
    }


@router.get("/health/ready", tags=["Monitoring"])
async def get_readiness():
    """Readiness probe: 200 when the moderation pipeline can serve, else 503."""
    runtime = await get_pipeline_runtime_async()
    body = {"ready": runtime.ready, "pipeline": runtime.describe()}
    return JSONResponse(status_code=200 if runtime.ready else 503, content=body)
