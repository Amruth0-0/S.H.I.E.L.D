"""
controllers/moderation.py
────────────────────
REST API routes for the S.H.I.E.L.D. moderation pipeline.

Endpoints
─────────
POST /moderation/audio            Run the full moderation pipeline on an audio segment.
GET  /moderation/{session_id}     Retrieve the last stored moderation result for a session.

Design
──────
Routes follow the thin-controller pattern:
  - Validate input (Pydantic schemas)
  - Call the ModerationPipeline service
  - Persist decision + audit log transactionally via models/crud.py
  - Return structured JSON responses

No business logic lives inside routes.

Auth (both endpoints require a JWT Bearer token)
────────────────────────────────────────────────
POST attaches the decision to a session owned by the caller (creating the
session row if needed); posting to another user's session returns 404.
GET returns 404 unless the caller owns the session or is an admin.
Each audio field is capped at MAX_AUDIO_SECONDS of 16-bit PCM and must have
an even byte length.

Storage (Phase 2)
─────────────────
Results are now persisted to the database using persist_moderation_event(),
which atomically writes a Decision row and an AuditLogEntry in a single
transaction. The in-memory result store from Phase 1 is removed.
"""

from __future__ import annotations

import base64
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from utils.logger import logger
from auth.jwt_handler import get_current_user
from auth.permissions import can_read_session, user_id_of
from models.session import get_db
from models import crud
from pipeline.factory import get_pipeline_runtime_async
from models.decision import ModerationDecision

from views.moderation import (
    AudioModerationRequest,
    ModerationResponse,
    _decision_to_response_data,
)

router = APIRouter(prefix="/moderation", tags=["Moderation"])


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post(
    "/audio",
    response_model=ModerationResponse,
    summary="Moderate an audio segment",
    description=(
        "Accepts a base64-encoded PCM audio segment, runs it through the "
        "SER → ASR → Toxicity → Decision pipeline, persists the decision and "
        "audit log entry to the database, and returns a structured moderation decision."
    ),
    responses={
        200: {"description": "Moderation decision returned successfully."},
        400: {"description": "Invalid audio encoding or empty audio."},
        401: {"description": "Missing or invalid access token."},
        404: {"description": "Session belongs to another user."},
        413: {"description": "Request body too large."},
        422: {"description": "Request validation error (including oversized or odd-length audio)."},
        500: {"description": "Internal pipeline error."},
        503: {"description": "Moderation models are not loaded (see GET /health)."},
    },
)
async def moderate_audio(
    request: AudioModerationRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> ModerationResponse:
    """Run the full moderation pipeline on a PCM audio segment."""
    user_id = user_id_of(current_user)

    # Ownership: decisions may only be attached to the caller's own session.
    session_record = await crud.get_session_record(db, request.session_id)
    if session_record is not None and session_record.user_id != user_id:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{request.session_id}' not found.",
        )

    runtime = await get_pipeline_runtime_async()
    if not runtime.ready:
        raise HTTPException(
            status_code=503,
            detail=f"Moderation models unavailable: {runtime.failure_summary()}",
        )
    pipeline = runtime.pipeline

    # Decode base64 audio
    try:
        pcm_bytes = base64.b64decode(request.audio_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid audio_base64 encoding.")

    rolling_pcm: Optional[bytes] = None
    if request.rolling_window_base64:
        try:
            rolling_pcm = base64.b64decode(request.rolling_window_base64)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid rolling_window_base64 encoding.")

    logger.info(
        f"[POST /moderation/audio] session={request.session_id} | "
        f"audio_bytes={len(pcm_bytes)} | "
        f"rolling_bytes={len(rolling_pcm) if rolling_pcm else 0}"
    )

    try:
        decision = await pipeline.process(
            pcm_bytes=pcm_bytes,
            session_id=request.session_id,
            sample_rate=request.sample_rate,
            rolling_pcm_window=rolling_pcm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[POST /moderation/audio] Pipeline error: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Internal pipeline error. Please try again.",
        )

    # Persist decision + audit entry transactionally
    try:
        # Ensure session record exists (create if not registered via WebSocket)
        if session_record is None:
            await crud.create_session_record(db, session_id=request.session_id, user_id=user_id)

        await crud.persist_moderation_event(db, decision)
    except Exception as exc:
        logger.error(f"[POST /moderation/audio] DB persistence error: {exc}")
        # Non-fatal: return the result even if persistence fails
        # so the real-time pipeline is not blocked by DB issues.

    return ModerationResponse(data=_decision_to_response_data(decision))


@router.get(
    "/{session_id}",
    response_model=ModerationResponse,
    summary="Get last moderation result for a session",
    description="Retrieves the most recently stored moderation decision for the given session ID from the database.",
    responses={
        200: {"description": "Last moderation result returned."},
        401: {"description": "Missing or invalid access token."},
        404: {"description": "No moderation result found for this session."},
    },
)
async def get_moderation_result(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> ModerationResponse:
    """Return the last stored moderation decision for a session from DB."""
    session_record = await crud.get_session_record(db, session_id)
    if session_record is None or not can_read_session(current_user, session_record.user_id):
        raise HTTPException(
            status_code=404,
            detail=f"No moderation result found for session '{session_id}'.",
        )

    decision_row = await crud.get_last_decision_for_session(db, session_id)
    if decision_row is None:
        raise HTTPException(
            status_code=404,
            detail=f"No moderation result found for session '{session_id}'.",
        )

    # Reconstruct a ModerationDecision-like object from the DB row
    decision = ModerationDecision(
        action=decision_row.action,
        reason=decision_row.reason,
        fusion_score=decision_row.fusion_score,
        emotion=decision_row.emotion,
        emotion_confidence=decision_row.emotion_confidence,
        ser_triggered=decision_row.ser_triggered,
        transcript=decision_row.transcript,
        asr_success=decision_row.asr_success,
        asr_fallback=decision_row.asr_fallback,
        toxicity_label=decision_row.toxicity_label,
        toxicity_confidence=decision_row.toxicity_confidence,
        session_id=decision_row.session_id,
        timestamp=decision_row.timestamp,
        ser_latency_ms=decision_row.ser_latency_ms,
        asr_latency_ms=decision_row.asr_latency_ms,
        toxicity_latency_ms=decision_row.toxicity_latency_ms,
        total_latency_ms=decision_row.total_latency_ms,
    )
    return ModerationResponse(data=_decision_to_response_data(decision))
