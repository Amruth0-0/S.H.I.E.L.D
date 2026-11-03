"""Transcript privacy: no transcript text in INFO logs, and TRANSCRIPT_RETENTION_DAYS purging."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy import event as sa_event, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from config.settings import settings
from utils.logger import describe_transcript
from models.crud import create_session_record, persist_moderation_event
from models.tables import AuditLogEntry, Base, Decision
from models.retention import PurgeResult, purge_expired_transcripts
from pipeline.asr_service import MockASRService
from pipeline.decision_engine import DecisionEngine, ModerationDecision
from pipeline.moderation_pipeline import ModerationPipeline
from config.pipeline_config import PipelineConfig
from pipeline.ser_service import MockSERInference
from pipeline.toxicity_service import MockToxicityInference

SECRET = "my phone number is five five five"
NOW = datetime(2026, 10, 9, 12, 0, tzinfo=timezone.utc)


# ── Logging ────────────────────────────────────────────────────────────────────

def _triggering_pipeline() -> ModerationPipeline:
    return ModerationPipeline(
        ser=MockSERInference(forced_emotion="angry", forced_confidence=0.95),
        asr=MockASRService(forced_transcript=SECRET),
        toxicity=MockToxicityInference(forced_label="safe", forced_confidence=0.9),
        engine=DecisionEngine(),
        config=PipelineConfig(),
    )


def _pipeline_records(caplog, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == level and "ModerationPipeline" in r.getMessage()]


def test_describe_transcript_hides_text():
    summary = describe_transcript(SECRET)
    assert SECRET not in summary and "five" not in summary
    assert summary.startswith(f"{len(SECRET)} chars, sha256=")
    assert summary == describe_transcript(SECRET)  # stable, so log lines can be matched


async def test_pipeline_info_log_has_no_transcript(caplog, monkeypatch):
    monkeypatch.setattr(settings, "LOG_TRANSCRIPTS", False)
    caplog.set_level(logging.DEBUG, logger="shield_backend")
    decision = await _triggering_pipeline().process(b"\x10\x00" * 8000, session_id="privacy_log")

    assert decision.transcript == SECRET  # still returned / stored
    info = _pipeline_records(caplog, logging.INFO)
    assert any(describe_transcript(SECRET) in m for m in info)
    assert not any(SECRET in r.getMessage() for r in caplog.records if "ModerationPipeline" in r.getMessage())


async def test_log_transcripts_setting_logs_text_at_debug_only(caplog, monkeypatch):
    monkeypatch.setattr(settings, "LOG_TRANSCRIPTS", True)
    caplog.set_level(logging.DEBUG, logger="shield_backend")
    await _triggering_pipeline().process(b"\x10\x00" * 8000, session_id="privacy_debug")

    assert any(SECRET in m for m in _pipeline_records(caplog, logging.DEBUG))
    assert not any(SECRET in m for m in _pipeline_records(caplog, logging.INFO))


# ── Retention ──────────────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", connect_args={"check_same_thread": False})

    @sa_event.listens_for(engine.sync_engine, "connect")
    def _fk_on(dbapi_conn, _):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


def _decision(session_id: str, transcript: str) -> ModerationDecision:
    return ModerationDecision(
        action="mute", reason="toxic", fusion_score=0.8, emotion="angry", emotion_confidence=0.9,
        ser_triggered=True, transcript=transcript, asr_success=True, asr_fallback=False,
        toxicity_label="toxic", toxicity_confidence=0.9, session_id=session_id, timestamp=0.0,
    )


async def _persist(db: AsyncSession, session_id: str, transcript: str, age_days: float) -> int:
    row, audit = await persist_moderation_event(db, _decision(session_id, transcript))
    created = NOW - timedelta(days=age_days)
    await db.execute(update(Decision).where(Decision.id == row.id).values(created_at=created))
    await db.execute(update(AuditLogEntry).where(AuditLogEntry.id == audit.id).values(timestamp=created))
    await db.flush()
    return row.id


async def _state(db: AsyncSession, decision_id: int) -> tuple[str, dict]:
    db.expire_all()
    decision = await db.get(Decision, decision_id)
    audit = (await db.execute(select(AuditLogEntry).where(AuditLogEntry.decision_id == decision_id))).scalar_one()
    return decision.transcript, json.loads(audit.payload_json)


async def test_purge_blanks_only_expired_transcripts(db):
    await create_session_record(db, session_id="retention")
    old = await _persist(db, "retention", "old words", age_days=31)
    new = await _persist(db, "retention", "new words", age_days=5)

    result = await purge_expired_transcripts(db, retention_days=30, now=NOW)

    assert result == PurgeResult(decisions=1, audit_entries=1)
    old_text, old_payload = await _state(db, old)
    assert old_text == "" and old_payload["transcript"] == ""
    assert old_payload["toxicity_label"] == "toxic"  # scores and labels survive
    new_text, new_payload = await _state(db, new)
    assert new_text == "new words" and new_payload["transcript"] == "new words"

    # Idempotent: nothing left to purge.
    assert await purge_expired_transcripts(db, retention_days=30, now=NOW) == PurgeResult()


@pytest.mark.parametrize("days", [None, 0])
async def test_purge_disabled(db, days):
    await create_session_record(db, session_id=f"keep_{days}")
    kept = await _persist(db, f"keep_{days}", "kept words", age_days=3650)

    assert await purge_expired_transcripts(db, retention_days=days, now=NOW) == PurgeResult()
    text, payload = await _state(db, kept)
    assert text == "kept words" and payload["transcript"] == "kept words"


def test_retention_setting_defaults_off_and_rejects_zero():
    from pydantic import ValidationError

    from config.settings import Settings

    assert Settings().TRANSCRIPT_RETENTION_DAYS is None
    assert Settings(TRANSCRIPT_RETENTION_DAYS=30).TRANSCRIPT_RETENTION_DAYS == 30
    with pytest.raises(ValidationError):
        Settings(TRANSCRIPT_RETENTION_DAYS=0)
