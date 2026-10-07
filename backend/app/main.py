from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.logger import logger
from app.websocket import router as websocket_router
from routes.health import router as health_router
from routes.status import router as status_router
from routes.moderation import router as moderation_router
from auth.routes import router as auth_router
from history.routes import router as history_router
from analytics.routes import router as analytics_router

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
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

    # Initialise the database (create tables on first run for SQLite desktop mode).
    # In PostgreSQL / cloud mode, apply migrations with: alembic upgrade head
    from db.session import init_db
    await init_db()
    logger.info(f"[DB] Persistence layer ready — {settings.async_database_url.split('?')[0]}")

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

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(health_router)
app.include_router(status_router)
app.include_router(websocket_router)
app.include_router(moderation_router)
app.include_router(auth_router)
app.include_router(history_router)
app.include_router(analytics_router)
