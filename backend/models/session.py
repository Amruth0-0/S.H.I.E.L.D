"""
models/session.py
─────────────
Async SQLAlchemy engine and session factory for the S.H.I.E.L.D. backend.

Design
──────
- Uses SQLAlchemy 2.x AsyncSession via create_async_engine.
- Default database: SQLite via aiosqlite driver (zero-config desktop mode).
- Cloud deployment: PostgreSQL via asyncpg (set DATABASE_URL env var).
- get_db() is a FastAPI dependency that provides an AsyncSession per request
  and automatically commits/rolls back on normal completion or exception.
- init_db() creates all tables at startup in development/SQLite mode.
  In PostgreSQL production, Alembic migrations manage schema changes.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool

from config.settings import settings
from utils.logger import logger
from models.tables import Base


# ── Engine & session factory ───────────────────────────────────────────────────

_connect_args: dict = {}
_is_sqlite = settings.async_database_url.startswith("sqlite")

if _is_sqlite:
    # SQLite requires check_same_thread=False for async usage.
    _connect_args = {"check_same_thread": False}

engine = create_async_engine(
    settings.async_database_url,
    echo=False,
    future=True,
    connect_args=_connect_args,
)

if _is_sqlite:
    # Enable foreign key constraint enforcement in SQLite so cascade deletes work.
    from sqlalchemy import text

    @sa_event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):  # noqa: ARG001
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ── FastAPI dependency ─────────────────────────────────────────────────────────

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that yields a per-request AsyncSession.

    Usage::

        @router.get("/example")
        async def example(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ── Database initialisation ────────────────────────────────────────────────────

async def init_db() -> None:
    """
    Create all ORM-declared tables if they do not yet exist.

    In SQLite desktop mode this replaces manual migration steps on first run.
    In PostgreSQL / cloud mode, use Alembic migrations instead:
        alembic upgrade head
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info(f"[DB] Tables created / verified against: {settings.async_database_url}")
