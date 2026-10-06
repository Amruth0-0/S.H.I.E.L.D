"""
backend/tests/conftest.py
─────────────────────────
Pytest configuration and global fixtures for backend tests.
"""

import pytest
import pytest_asyncio
from db.models import Base
from db.session import engine


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_test_db():
    """Ensure a clean database schema before running backend tests."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
