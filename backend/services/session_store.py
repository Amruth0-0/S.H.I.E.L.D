"""Database writes for live WebSocket sessions: claim, decisions and close."""

from __future__ import annotations

from typing import Optional

from models.decision import ModerationDecision
from utils.logger import logger


async def _claim_session_record(session_id: str, user_id: Optional[int]) -> bool:
    """
    Create the DB row for session_id owned by user_id, or verify an existing
    row already belongs to user_id. Returns False if it belongs to someone else.
    Raises on DB errors so the caller fails closed.
    """
    from models.session import AsyncSessionLocal
    from models import crud as db_crud
    async with AsyncSessionLocal() as db:
        existing = await db_crud.get_session_record(db, session_id)
        if existing is not None:
            return existing.user_id == user_id
        await db_crud.create_session_record(db, session_id=session_id, user_id=user_id)
        await db_crud.create_audit_entry(
            db,
            event_type="session_created",
            session_id=session_id,
            payload={"session_id": session_id, "user_id": user_id},
        )
        await db.commit()
        return True


async def _persist_session_close(
    session_id: str,
    bytes_received: int,
    chunks_produced: int,
    speech_chunks: int,
    dropped_chunks: int,
) -> None:
    """Persist session final stats and audit log; failures are logged, not raised."""
    try:
        from models.session import AsyncSessionLocal
        from models import crud as db_crud
        async with AsyncSessionLocal() as db:
            await db_crud.update_session_stats(
                db,
                session_id=session_id,
                bytes_received=bytes_received,
                chunks_produced=chunks_produced,
                speech_chunks=speech_chunks,
                dropped_chunks=dropped_chunks,
                is_active=False,
            )
            await db_crud.close_session_record(db, session_id)
            await db_crud.create_audit_entry(
                db,
                event_type="session_ended",
                session_id=session_id,
                payload={
                    "session_id": session_id,
                    "bytes_received": bytes_received,
                    "chunks_produced": chunks_produced,
                    "speech_chunks": speech_chunks,
                    "dropped_chunks": dropped_chunks,
                },
            )
            await db.commit()
    except Exception as exc:
        logger.error(f"[WS] Failed to persist session end stats for '{session_id}': {exc}")


async def _persist_decision(session_id: str, decision: ModerationDecision) -> Optional[int]:
    """Persist a moderation decision + audit entry and return the Decision row id.

    Failures are logged, not raised (returns None).
    """
    try:
        from models.session import AsyncSessionLocal
        from models import crud as db_crud
        async with AsyncSessionLocal() as db:
            if await db_crud.get_session_record(db, session_id) is None:
                await db_crud.create_session_record(db, session_id=session_id)
            decision_row, _ = await db_crud.persist_moderation_event(db, decision)
            await db.commit()
            return decision_row.id
    except Exception as exc:
        logger.error(f"[WS] Failed to persist decision for '{session_id}': {exc}")
        return None
