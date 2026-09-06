"""
moderation.py
─────────────
REST API routes for the S.H.I.E.L.D. moderation pipeline.

Endpoints
─────────
POST /moderate/audio            Run the full moderation pipeline on an audio segment.
GET  /moderation/{session_id}   Retrieve the last stored moderation result for a session.

Design
──────
Routes follow the thin-controller pattern:
  - Validate input (Pydantic schemas)
  - Call the ModerationPipeline service
  - Return structured JSON responses

No business logic lives inside routes.

Storage
───────
Results are stored in an in-memory dict keyed by session_id.  This is
sufficient for Phase 1 development.  A persistent store (Redis / DB) can be
dropped in behind the same interface later.
"""

from __future__ import annotations

import base64
import time
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.logger import logger
from pipeline.moderation_pipeline import ModerationPipeline, default_pipeline
from pipeline.decision_engine import ModerationDecision

router = APIRouter(prefix="/moderation", tags=["Moderation"])

# ── In-memory result store ─────────────────────────────────────────────────────
# Maps session_id → most recent ModerationDecision for that session.
_result_store: dict[str, ModerationDecision] = {}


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
        "SER → ASR → Toxicity → Decision pipeline, and returns a structured "
        "moderation decision."
    ),
    responses={
        200: {"description": "Moderation decision returned successfully."},
        400: {"description": "Invalid audio encoding or empty audio."},
        422: {"description": "Request validation error."},
        500: {"description": "Internal pipeline error."},
    },
)
async def moderate_audio(
    request: AudioModerationRequest,
) -> ModerationResponse:
    """Run the full moderation pipeline on a PCM audio segment."""
    pipeline = default_pipeline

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

    # Persist latest result for retrieval
    _result_store[request.session_id] = decision

    return ModerationResponse(data=_decision_to_response_data(decision))


@router.get(
    "/{session_id}",
    response_model=ModerationResponse,
    summary="Get last moderation result for a session",
    description="Retrieves the most recently stored moderation decision for the given session ID.",
    responses={
        200: {"description": "Last moderation result returned."},
        404: {"description": "No moderation result found for this session."},
    },
)
async def get_moderation_result(session_id: str) -> ModerationResponse:
    """Return the last stored moderation decision for a session."""
    decision = _result_store.get(session_id)
    if decision is None:
        raise HTTPException(
            status_code=404,
            detail=f"No moderation result found for session '{session_id}'.",
        )
    return ModerationResponse(data=_decision_to_response_data(decision))
