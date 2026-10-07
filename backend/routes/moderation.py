"""
routes/moderation.py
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
  - Persist decision + audit log transactionally via db/crud.py
  - Return structured JSON responses

No business logic lives inside routes.

Storage (Phase 2)
─────────────────
Results are now persisted to the database using persist_moderation_event(),
which atomically writes a Decision row and an AuditLogEntry in a single
transaction. The in-memory result store from Phase 1 is removed.
"""

from __future__ import annotations

import base64
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.logger import logger
from db.session import get_db
from db import crud
from pipeline.factory import get_pipeline_runtime_async
from pipeline.decision_engine import ModerationDecision

router = APIRouter(prefix="/moderation", tags=["Moderation"])


# ── Request / Response schemas ─────────────────────────────────────────────────

class AudioModerationRequest(BaseModel):
    """Request body for POST /moderate/audio."""

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique session identifier.",
        examples=["session_abc123"],
    )
    audio_base64: str = Field(
        ...,
        description="Base64-encoded raw 16-bit little-endian mono PCM audio bytes.",
    )
    sample_rate: int = Field(
        default=16000,
        ge=8000,
        le=48000,
        description="Audio sample rate in Hz.",
    )
    rolling_window_base64: Optional[str] = Field(
        default=None,
        description=(
            "Optional base64-encoded rolling context window (last N seconds of audio) "
            "to provide richer ASR context.  Falls back to audio_base64 when absent."
        ),
    )

    @field_validator("audio_base64")
    @classmethod
    def validate_base64(cls, value: str) -> str:
        """Ensure the audio_base64 field is valid base64."""
        try:
            decoded = base64.b64decode(value, validate=True)
        except Exception:
            raise ValueError("audio_base64 must be a valid base64-encoded string.")
        if len(decoded) == 0:
            raise ValueError("audio_base64 must not decode to empty bytes.")
        return value

    @field_validator("rolling_window_base64")
    @classmethod
    def validate_rolling_window(cls, value: Optional[str]) -> Optional[str]:
        """Ensure the rolling_window_base64 field is valid base64 when provided."""
        if value is None:
            return value
        try:
            base64.b64decode(value, validate=True)
        except Exception:
            raise ValueError("rolling_window_base64 must be a valid base64-encoded string.")
        return value


class ModerationResultData(BaseModel):
    """Structured data payload in a successful moderation response."""

    session_id: str
    action: str
    reason: str
    emotion: str
    emotion_confidence: float
    transcript: str
    toxicity: str
    toxicity_confidence: float
    fusion_score: float
    asr_success: bool
    asr_fallback: bool
    ser_latency_ms: float
    asr_latency_ms: float
    toxicity_latency_ms: float
    total_latency_ms: float
    timestamp: float


class ModerationResponse(BaseModel):
    """Standard success response wrapper."""

    success: bool = True
    data: ModerationResultData


class ErrorResponse(BaseModel):
    """Standard error response wrapper."""

    success: bool = False
    error: dict


# ── Helper ─────────────────────────────────────────────────────────────────────

def _decision_to_response_data(decision: ModerationDecision) -> ModerationResultData:
    """Convert a ModerationDecision dataclass to the API response schema."""
    return ModerationResultData(
        session_id=decision.session_id,
        action=decision.action,
        reason=decision.reason,
        emotion=decision.emotion,
        emotion_confidence=decision.emotion_confidence,
        transcript=decision.transcript,
        toxicity=decision.toxicity_label,
        toxicity_confidence=decision.toxicity_confidence,
        fusion_score=decision.fusion_score,
        asr_success=decision.asr_success,
        asr_fallback=decision.asr_fallback,
        ser_latency_ms=decision.ser_latency_ms,
        asr_latency_ms=decision.asr_latency_ms,
        toxicity_latency_ms=decision.toxicity_latency_ms,
        total_latency_ms=decision.total_latency_ms,
        timestamp=decision.timestamp,
    )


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
        422: {"description": "Request validation error."},
        500: {"description": "Internal pipeline error."},
        503: {"description": "Moderation models are not loaded (see GET /health)."},
    },
)
async def moderate_audio(
    request: AudioModerationRequest,
    db: AsyncSession = Depends(get_db),
) -> ModerationResponse:
    """Run the full moderation pipeline on a PCM audio segment."""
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
        session_record = await crud.get_session_record(db, request.session_id)
        if session_record is None:
            await crud.create_session_record(db, session_id=request.session_id)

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
        404: {"description": "No moderation result found for this session."},
    },
)
async def get_moderation_result(
    session_id: str,
    db: AsyncSession = Depends(get_db),
) -> ModerationResponse:
    """Return the last stored moderation decision for a session from DB."""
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
