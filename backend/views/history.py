"""Response shapes for /history."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel

class SessionSummary(BaseModel):
    session_id: str
    user_id: Optional[int]
    created_at: str
    ended_at: Optional[str]
    bytes_received: int
    chunks_produced: int
    speech_chunks: int
    dropped_chunks: int
    is_active: bool


class PaginatedSessionsResponse(BaseModel):
    success: bool = True
    total: int
    limit: int
    offset: int
    sessions: List[SessionSummary]


class SessionDetailResponse(BaseModel):
    success: bool = True
    session: SessionSummary


class DecisionSummary(BaseModel):
    id: int
    session_id: str
    action: str
    reason: str
    fusion_score: float
    emotion: str
    emotion_confidence: float
    ser_triggered: bool
    transcript: str
    asr_success: bool
    asr_fallback: bool
    toxicity_label: str
    toxicity_confidence: float
    ser_latency_ms: float
    asr_latency_ms: float
    toxicity_latency_ms: float
    total_latency_ms: float
    timestamp: float
    created_at: str


class PaginatedDecisionsResponse(BaseModel):
    success: bool = True
    session_id: str
    total: int
    limit: int
    offset: int
    decisions: List[DecisionSummary]


class DeleteResponse(BaseModel):
    success: bool = True
    message: str


def _fmt_dt(dt) -> str:
    """Format a datetime or None as ISO string."""
    if dt is None:
        return ""
    return dt.isoformat()
