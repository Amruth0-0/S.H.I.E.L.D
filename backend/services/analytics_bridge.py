"""Loads shield_analytics and runs its synchronous code off the event loop."""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy.engine import make_url

from config.settings import settings

logger = logging.getLogger(__name__)

# shield_analytics lives at the repository root, next to backend/.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_shield_analytics_importable() -> None:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))


def _analytics_attr(module: str, name: str) -> Any:
    """
    Import ``shield_analytics.<module>.<name>``.

    The repo root is added to sys.path so the backend works when started from
    backend/ without PYTHONPATH. An import failure becomes a JSON 500 instead
    of an unhandled ModuleNotFoundError.
    """
    _ensure_shield_analytics_importable()
    try:
        return getattr(importlib.import_module(f"shield_analytics.{module}"), name)
    except (ImportError, AttributeError) as exc:
        logger.error("analytics: cannot import shield_analytics.%s.%s: %s", module, name, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analytics unavailable: could not import shield_analytics.{module} ({exc}).",
        )


def _sync_db_url() -> str:
    """
    Convert the async SQLAlchemy URL to a synchronous equivalent.

    The shield_analytics package uses synchronous SQLAlchemy; the FastAPI
    backend uses async. We swap only the driver name (sqlite+aiosqlite →
    sqlite, postgresql+asyncpg → postgresql) so the database path is kept
    verbatim — relative sqlite paths stay relative.
    """
    url = make_url(settings.async_database_url)
    sync_driver = {"sqlite+aiosqlite": "sqlite", "postgresql+asyncpg": "postgresql"}.get(url.drivername)
    if sync_driver is not None:
        url = url.set(drivername=sync_driver)
    return url.render_as_string(hide_password=False)


async def _run_sync(func, *args, **kwargs):
    """Run a blocking function in the default thread executor."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, partial(func, *args, **kwargs))
