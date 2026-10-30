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
- ``DEBUG`` is enabled and test-only secrets are set, so neither the built-in
  defaults nor a developer's ``backend/.env`` secrets affect the tests.
- The repo root is put on ``sys.path`` so analytics routes can import
  ``shield_analytics``.
- The login rate limiter is reset between tests so lockout tests cannot leak.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("PIPELINE_MODE", "mock")
os.environ.setdefault("DEBUG", "true")
# Environment variables beat backend/.env, so a developer's .env (e.g. a fresh
# copy of .env.example with empty secrets) cannot break token signing in tests.
os.environ.setdefault("JWT_SECRET_KEY", "pytest-only-jwt-secret-key-not-for-production")
os.environ.setdefault("AUTH_SECRET_TOKEN", "pytest-only-auth-secret-token")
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
    from models.tables import Base
    from models.session import engine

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


@pytest.fixture(autouse=True)
def _reset_login_rate_limiter():
    from auth.rate_limit import login_rate_limiter

    login_rate_limiter.reset()
    yield
    login_rate_limiter.reset()


@pytest.fixture
def ws_token() -> str:
    """JWT access token of a freshly registered user, for /ws/audio tests."""
    import uuid

    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    username = f"ws_{uuid.uuid4().hex[:10]}"
    password = "wstestpass1"
    assert client.post("/auth/register", json={"username": username, "password": password}).status_code == 201
    login = client.post("/auth/login", json={"username": username, "password": password})
    return login.json()["tokens"]["access_token"]
