from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from config.settings import settings
from utils.logger import enable_transcript_debug_logging, install_token_redaction, logger
from controllers.websocket import router as websocket_router
from controllers.health import router as health_router
from controllers.status import router as status_router
from controllers.moderation import router as moderation_router
from controllers.auth import router as auth_router
from controllers.history import router as history_router
from controllers.analytics import router as analytics_router
from controllers.sessions import router as sessions_router

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    problems = settings.security_problems()
    if problems:
        for problem in problems:
            logger.error(f"[Config] {problem}")
        raise RuntimeError(
            "Refusing to start with insecure configuration (set real secrets in backend/.env, "
            "or DEBUG=true for local development): " + " | ".join(problems)
        )
    if settings.DEBUG:
        logger.warning("[Config] DEBUG mode enabled — insecure defaults are permitted. Do not use in production.")
    if settings.static_ws_token_enabled:
        logger.warning("[Config] ALLOW_STATIC_WS_TOKEN enabled — /ws/audio accepts the shared static secret.")
    if settings.LOG_TRANSCRIPTS:
        enable_transcript_debug_logging()
        logger.warning("[Config] LOG_TRANSCRIPTS enabled — transcript text is written to the log at DEBUG level.")

    logger.info(f"Starting {settings.PROJECT_NAME} v{settings.VERSION}...")
    logger.info(
        f"Audio Contract: {settings.SAMPLE_RATE}Hz {settings.CHANNELS}ch | "
        f"Window: {settings.CHUNK_DURATION_MS}ms (Overlap: {settings.CHUNK_OVERLAP_MS}ms)"
    )
    logger.info(
        f"Pipeline Config: mode={settings.PIPELINE_MODE} | "
        f"ASR window={settings.PIPELINE_ASR_WINDOW_SECONDS}s | "
        f"Whisper={settings.WHISPER_MODEL_SIZE} | "
        f"Fusion weights: emotion={settings.PIPELINE_EMOTION_WEIGHT}, "
        f"toxicity={settings.PIPELINE_TOXICITY_WEIGHT}"
    )

    from services.vad import log_vad_engine
    log_vad_engine()

    # Initialise the database (create tables on first run for SQLite desktop mode).
    # In PostgreSQL / cloud mode, apply migrations with: alembic upgrade head
    from models.session import init_db
    await init_db()
    logger.info(f"[DB] Persistence layer ready — {settings.async_database_url.split('?')[0]}")

    from models.retention import purge_expired_transcripts_on_startup
    await purge_expired_transcripts_on_startup()

    # Load moderation models up front so the first session does not pay the
    # cost and GET /health reports real readiness from the start.
    from pipeline.factory import get_pipeline_runtime_async
    runtime = await get_pipeline_runtime_async()
    if runtime.ready:
        logger.info(f"[Pipeline] Ready — mode={runtime.mode}")
    else:
        logger.error(f"[Pipeline] NOT ready — {runtime.failure_summary()}. Audio sessions will be refused.")

    yield

    logger.info(f"Shutting down {settings.PROJECT_NAME}...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="S.H.I.E.L.D. Real-Time Audio Moderation Backend Infrastructure",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# The /ws/audio JWT travels as ?token=; keep it out of uvicorn's request logs.
install_token_redaction()

@app.middleware("http")
async def limit_request_body(request: Request, call_next):
    """Reject requests whose declared Content-Length exceeds the route's body cap.

    Audio uploads (POST /sessions/{id}/analyze) use MAX_UPLOAD_BYTES; the route
    also enforces it while streaming the body. Everything else uses
    MAX_REQUEST_BODY_BYTES.
    """
    path = request.url.path
    is_upload = path.startswith("/sessions/") and path.endswith("/analyze")
    limit = settings.MAX_UPLOAD_BYTES if is_upload else settings.MAX_REQUEST_BODY_BYTES
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            too_large = int(content_length) > limit
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
        if too_large:
            return JSONResponse(status_code=413, content={"detail": "Request body too large."})
    return await call_next(request)


# Configure CORS Middleware (explicit origins only — "*" is rejected at startup)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in settings.CORS_ORIGINS if o != "*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(health_router)
app.include_router(status_router)
app.include_router(websocket_router)
app.include_router(moderation_router)
app.include_router(auth_router)
app.include_router(history_router)
app.include_router(analytics_router)
app.include_router(sessions_router)
