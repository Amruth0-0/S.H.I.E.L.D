"""
models/retention.py
───────────────
Transcript retention (``TRANSCRIPT_RETENTION_DAYS``).

Transcripts are the only stored field that holds what a speaker said, so they
are the one thing with a TTL: once a decision is older than the retention
period its transcript is blanked — in the ``decisions`` row and in the copy
kept in its ``moderation_decision`` audit payload. Scores, labels, actions
and latencies are kept so history and analytics still work.

The purge runs at startup (see ``app/main.py``) and can be called at any time:

    python -m models.retention            # from backend/, uses backend/.env
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings
from utils.logger import logger
from models.tables import AuditLogEntry, Decision


@dataclass(frozen=True)
class PurgeResult:
    """How many rows had their transcript blanked."""

    decisions: int = 0
    audit_entries: int = 0


async def purge_expired_transcripts(
    db: AsyncSession,
    retention_days: Optional[int],
    now: Optional[datetime] = None,
) -> PurgeResult:
    """Blank transcripts of decisions created more than ``retention_days`` ago.

    ``retention_days`` of None (or below 1) disables the purge. The caller
    owns the transaction (commit afterwards).
    """
    if retention_days is None or retention_days < 1:
        return PurgeResult()
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=retention_days)

    decisions = await db.execute(
        update(Decision)
        .where(Decision.created_at < cutoff, Decision.transcript != "")
        .values(transcript="")
        .execution_options(synchronize_session=False)
    )

    # Audit payloads are JSON text; rewrite only those still holding a transcript.
    entries = (
        await db.execute(
            select(AuditLogEntry).where(
                AuditLogEntry.event_type == "moderation_decision",
                AuditLogEntry.timestamp < cutoff,
                AuditLogEntry.payload_json.like('%"transcript"%'),
            )
        )
    ).scalars()
    audit_count = 0
    for entry in entries:
        payload = json.loads(entry.payload_json or "{}")
        if payload.get("transcript"):
            payload["transcript"] = ""
            entry.payload_json = json.dumps(payload)
            audit_count += 1
    await db.flush()

    return PurgeResult(decisions=decisions.rowcount or 0, audit_entries=audit_count)


async def purge_expired_transcripts_on_startup() -> PurgeResult:
    """Apply ``settings.TRANSCRIPT_RETENTION_DAYS`` in its own transaction."""
    days = settings.TRANSCRIPT_RETENTION_DAYS
    if days is None:
        logger.info("[Retention] TRANSCRIPT_RETENTION_DAYS not set — transcripts are kept until their session is deleted.")
        return PurgeResult()

    from models.session import AsyncSessionLocal  # noqa: PLC0415 — engine is created on import

    async with AsyncSessionLocal() as db:
        result = await purge_expired_transcripts(db, days)
        await db.commit()
    logger.info(
        f"[Retention] Transcripts older than {days} day(s) blanked: "
        f"{result.decisions} decision(s), {result.audit_entries} audit entr(y/ies)."
    )
    return result


if __name__ == "__main__":
    asyncio.run(purge_expired_transcripts_on_startup())
