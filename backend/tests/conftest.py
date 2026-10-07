"""
backend/tests/conftest.py
─────────────────────────
Pytest configuration and global fixtures for backend tests.
"""

import os
import tempfile
import pytest
import pytest_asyncio
from db.models import Base
from db.session import engine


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


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_test_db():
    """Ensure a clean database schema before running backend tests.

    Runs only against a temp-file or in-memory SQLite database; anything
    else raises, protecting real databases from being dropped.
    """
    try:
        url = engine.url.render_as_string(hide_password=False)
    except Exception:
        url = str(engine.url)
    if not _target_is_safe(url):
        pytest.exit(
            f"Refusing to reset schema against non-temp database: {url}",
            returncode=3,
        )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
