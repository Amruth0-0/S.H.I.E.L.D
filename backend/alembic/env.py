"""
alembic/env.py
──────────────
Async-compatible Alembic environment for the S.H.I.E.L.D. persistence layer.

Supports both SQLite (desktop) and PostgreSQL (cloud) via DATABASE_URL.
Uses asyncio run_sync so migrations run against the same async engine used
by the application — no synchronous driver required.

Usage:
    alembic revision --autogenerate -m "description"
    alembic upgrade head
"""

import asyncio
import os
import sys
from logging.config import fileConfig

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import pool

from alembic import context

# Ensure the backend package root is on sys.path so imports resolve.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import settings  # noqa: E402
from models.tables import Base       # noqa: E402

# ── Alembic config ─────────────────────────────────────────────────────────────

alembic_config = context.config

if alembic_config.config_file_name is not None:
    fileConfig(alembic_config.config_file_name)

# Override sqlalchemy.url from application settings so DATABASE_URL env var
# is the single source of truth for both the app and migrations.
alembic_config.set_main_option("sqlalchemy.url", settings.async_database_url)

target_metadata = Base.metadata


# ── Offline mode ───────────────────────────────────────────────────────────────

def run_migrations_offline() -> None:
    """Generate SQL scripts without connecting to the database."""
    url = alembic_config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


# ── Online async mode ──────────────────────────────────────────────────────────

def do_run_migrations(connection):
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create the async engine and run migrations via run_sync."""
    url = alembic_config.get_main_option("sqlalchemy.url")
    connectable = create_async_engine(url, poolclass=pool.NullPool)
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


# ── Entry point ────────────────────────────────────────────────────────────────

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
