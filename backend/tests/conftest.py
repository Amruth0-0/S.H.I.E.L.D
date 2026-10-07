"""
backend/tests/conftest.py
─────────────────────────
Shared pytest setup for the backend suite.

Runs before any test module imports ``app``:

- ``PIPELINE_MODE=mock`` is set explicitly (unless already set) so the
  default pipeline uses deterministic mocks.  Tests that exercise real model
  adapters build their own runtime and install it with
  ``pipeline.factory.set_pipeline_runtime``.
- ``DATABASE_URL`` defaults to a throwaway SQLite file, so a bare ``pytest``
  works.  The schema is reset once per session — but only against a temp or
  in-memory database; anything else aborts, protecting real databases.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("PIPELINE_MODE", "mock")
if "DATABASE_URL" not in os.environ:
    _db_dir = tempfile.mkdtemp(prefix="shield-tests-")
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{Path(_db_dir) / 'test.db'}"


def _target_is_safe(url: str) -> bool:
    """A schema reset is only allowed against a temp or in-memory database."""
    if ":memory:" in url:
        return True
    prefixes = ("sqlite+aiosqlite:///", "sqlite:///")
    for prefix in prefixes:
        if url.startswith(prefix):
            path = url[len(prefix):]
            if not path or path.startswith("//"):
                # relative ("./x") paths can never be temp-scoped
                return False
            try:
                real = os.path.realpath(path)
            except Exception:
                return False
            return real.startswith(os.path.realpath(tempfile.gettempdir()))
    return False


@pytest.fixture(scope="session", autouse=True)
def _create_schema():
    from db.models import Base
    from db.session import engine

    try:
        url = engine.url.render_as_string(hide_password=False)
    except Exception:
        url = str(engine.url)
    if not _target_is_safe(url):
        pytest.exit(
            f"Refusing to reset schema against non-temp database: {url}",
            returncode=3,
        )

    async def _reset() -> None:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)
        await engine.dispose()  # don't carry pooled connections across event loops

    asyncio.run(_reset())
    yield
