"""
tests/test_db_persistence.py
────────────────────────────
Tests for the database persistence layer: models, CRUD operations,
session lifecycle, transactional integrity, pagination.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

from models.tables import Base, User, Session, Decision, AuditLogEntry
from models.crud import (
    create_user,
    get_user_by_username,
    get_user_by_id,
    create_session_record,
    get_session_record,
    list_sessions,
    update_session_stats,
    close_session_record,
    delete_session_record,
    create_decision_record,
    get_last_decision_for_session,
    list_decisions_for_session,
    create_audit_entry,
    persist_moderation_event,
)
from pipeline.decision_engine import ModerationDecision
from auth.password import hash_password


# ── In-memory SQLite test engine ──────────────────────────────────────────────

TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture(scope="function")
async def db():
    """Provide a fresh in-memory SQLite session per test function."""
    from sqlalchemy import event as sa_event
    engine = create_async_engine(
        TEST_DATABASE_URL, connect_args={"check_same_thread": False}
    )

    # Enable cascade deletes in SQLite
    @sa_event.listens_for(engine.sync_engine, "connect")
    def _set_fk_pragma(dbapi_conn, _):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session
        await session.rollback()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


def _make_decision(session_id: str = "sess_001") -> ModerationDecision:
    return ModerationDecision(
        action="mute",
        reason="High anger and toxic language detected.",
        fusion_score=0.82,
        emotion="angry",
        emotion_confidence=0.91,
        ser_triggered=True,
        transcript="You're an idiot.",
        asr_success=True,
        asr_fallback=False,
        toxicity_label="toxic",
        toxicity_confidence=0.77,
        session_id=session_id,
        timestamp=1700000000.0,
        ser_latency_ms=120.5,
        asr_latency_ms=300.0,
        toxicity_latency_ms=80.0,
        total_latency_ms=500.5,
    )


# ── User CRUD tests ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestUserCRUD:
    async def test_create_user(self, db: AsyncSession):
        user = await create_user(db, username="alice", hashed_password=hash_password("secret"))
        assert user.id is not None
        assert user.username == "alice"
        assert user.role == "moderator"

    async def test_get_user_by_username(self, db: AsyncSession):
        await create_user(db, username="bob", hashed_password=hash_password("pass"))
        user = await get_user_by_username(db, "bob")
        assert user is not None
        assert user.username == "bob"

    async def test_get_user_by_username_not_found(self, db: AsyncSession):
        user = await get_user_by_username(db, "ghost")
        assert user is None

    async def test_get_user_by_id(self, db: AsyncSession):
        user = await create_user(db, username="carol", hashed_password=hash_password("pass"))
        fetched = await get_user_by_id(db, user.id)
        assert fetched is not None
        assert fetched.username == "carol"


# ── Session CRUD tests ────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestSessionCRUD:
    async def test_create_session(self, db: AsyncSession):
        session = await create_session_record(db, session_id="sess_001")
        assert session.session_id == "sess_001"
        assert session.is_active is True

    async def test_get_session(self, db: AsyncSession):
        await create_session_record(db, session_id="sess_002")
        session = await get_session_record(db, "sess_002")
        assert session is not None

    async def test_get_session_not_found(self, db: AsyncSession):
        assert await get_session_record(db, "does_not_exist") is None

    async def test_list_sessions_pagination(self, db: AsyncSession):
        for i in range(5):
            await create_session_record(db, session_id=f"ls_sess_{i}")
        sessions, total = await list_sessions(db, limit=3, offset=0)
        assert total == 5
        assert len(sessions) == 3

    async def test_list_sessions_offset(self, db: AsyncSession):
        for i in range(4):
            await create_session_record(db, session_id=f"off_sess_{i}")
        sessions, total = await list_sessions(db, limit=2, offset=2)
        assert total == 4
        assert len(sessions) == 2

    async def test_update_session_stats(self, db: AsyncSession):
        await create_session_record(db, session_id="stat_sess")
        await update_session_stats(
            db,
            session_id="stat_sess",
            bytes_received=1024,
            chunks_produced=10,
            speech_chunks=8,
            dropped_chunks=2,
        )
        session = await get_session_record(db, "stat_sess")
        assert session.bytes_received == 1024
        assert session.chunks_produced == 10

    async def test_close_session(self, db: AsyncSession):
        await create_session_record(db, session_id="close_sess")
        await close_session_record(db, "close_sess")
        session = await get_session_record(db, "close_sess")
        assert session.is_active is False
        assert session.ended_at is not None

    async def test_delete_session_returns_true(self, db: AsyncSession):
        await create_session_record(db, session_id="del_sess")
        deleted = await delete_session_record(db, "del_sess")
        assert deleted is True
        assert await get_session_record(db, "del_sess") is None

    async def test_delete_nonexistent_session_returns_false(self, db: AsyncSession):
        deleted = await delete_session_record(db, "never_existed")
        assert deleted is False


# ── Decision CRUD tests ───────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestDecisionCRUD:
    async def test_create_decision_record(self, db: AsyncSession):
        await create_session_record(db, session_id="dec_sess")
        decision = _make_decision("dec_sess")
        row = await create_decision_record(db, decision)
        assert row.id is not None
        assert row.action == "mute"
        assert row.fusion_score == 0.82

    async def test_get_last_decision(self, db: AsyncSession):
        await create_session_record(db, session_id="last_sess")
        for _ in range(3):
            await create_decision_record(db, _make_decision("last_sess"))
        last = await get_last_decision_for_session(db, "last_sess")
        assert last is not None

    async def test_list_decisions_pagination(self, db: AsyncSession):
        await create_session_record(db, session_id="pag_sess")
        for _ in range(10):
            await create_decision_record(db, _make_decision("pag_sess"))
        decisions, total = await list_decisions_for_session(db, "pag_sess", limit=4, offset=0)
        assert total == 10
        assert len(decisions) == 4


# ── Transactional integrity tests ─────────────────────────────────────────────

@pytest.mark.asyncio
class TestTransactionalPersistence:
    async def test_persist_moderation_event_creates_both_rows(self, db: AsyncSession):
        await create_session_record(db, session_id="tx_sess")
        decision = _make_decision("tx_sess")
        decision_row, audit_row = await persist_moderation_event(db, decision)

        assert decision_row.id is not None
        assert audit_row.id is not None
        assert audit_row.decision_id == decision_row.id
        assert audit_row.event_type == "moderation_decision"

    async def test_cascade_delete_removes_decisions_and_audit(self, db: AsyncSession):
        await create_session_record(db, session_id="cascade_sess")
        decision = _make_decision("cascade_sess")
        await persist_moderation_event(db, decision)

        deleted = await delete_session_record(db, "cascade_sess")
        assert deleted is True

        # Verify decisions are gone too (cascade worked)
        decisions, total = await list_decisions_for_session(db, "cascade_sess")
        assert total == 0

    async def test_no_decision_for_missing_session(self, db: AsyncSession):
        last = await get_last_decision_for_session(db, "absent_session")
        assert last is None
