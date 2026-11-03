"""Request and response shapes for /moderation."""

from __future__ import annotations

import base64
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from config.settings import settings
from models.decision import ModerationDecision

# Base64 length of the largest accepted decoded PCM payload.
MAX_AUDIO_BASE64_CHARS = 4 * -(-settings.max_audio_bytes // 3)


def _decode_pcm_base64(value: str, field: str) -> bytes:
    try:
        decoded = base64.b64decode(value, validate=True)
    except Exception:
        raise ValueError(f"{field} must be a valid base64-encoded string.")
    if len(decoded) % settings.SAMPLE_WIDTH != 0:
        raise ValueError(f"{field} must decode to 16-bit PCM (even byte length).")
    return decoded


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
        max_length=MAX_AUDIO_BASE64_CHARS,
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
        max_length=MAX_AUDIO_BASE64_CHARS,
        description=(
            "Optional base64-encoded rolling context window (last N seconds of audio) "
            "to provide richer ASR context.  Falls back to audio_base64 when absent."
        ),
    )

    @field_validator("audio_base64")
    @classmethod
    def validate_base64(cls, value: str) -> str:
        """Ensure the audio_base64 field is valid base64 16-bit PCM."""
        decoded = _decode_pcm_base64(value, "audio_base64")
        if len(decoded) == 0:
            raise ValueError("audio_base64 must not decode to empty bytes.")
        return value

    @field_validator("rolling_window_base64")
    @classmethod
    def validate_rolling_window(cls, value: Optional[str]) -> Optional[str]:
        """Ensure the rolling_window_base64 field is valid base64 when provided."""
        if value is None:
            return value
        _decode_pcm_base64(value, "rolling_window_base64")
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
