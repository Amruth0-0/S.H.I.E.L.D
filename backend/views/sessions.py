"""Response shapes for /sessions events and uploads (frontend ModerationEvent)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field

from models.decision import ModerationDecision
from pipeline.ser_service import SERResult

# Most → least severe; the upload summary reports the most severe decision.
_ACTION_RANK = {"mute": 4, "mask": 3, "flag_for_review": 2, "warn": 1, "allow": 0}


class EmotionOut(BaseModel):
    emotion: str
    confidence: float
    timestamp: str


class ToxicityOut(BaseModel):
    label: str
    confidence: float
    timestamp: str
    isToxic: bool
    score: float = 0.0  # P(toxic); `confidence` is the label's confidence


class ModerationEventOut(BaseModel):
    id: str
    sessionId: str
    timestamp: str
    emotion: EmotionOut
    toxicity: ToxicityOut
    transcript: str
    severity: str
    action: str
    reason: str
    fusionScore: float
    latencyMs: float
    chunkId: Optional[str] = None
    startSec: float
    endSec: float


class AnalyzeResult(BaseModel):
    """Summary (most severe decision) plus every decision as an event."""

    sessionId: str
    eventId: str
    transcript: str
    emotion: EmotionOut
    toxicity: ToxicityOut
    severity: str
    action: str
    reason: str
    events: List[ModerationEventOut]
    chunksAnalyzed: int
    speechChunks: int
    durationSec: float


class AnalyzeTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to moderate.")


def _summarise(
    session_id: str,
    decisions: List[tuple[ModerationDecision, dict]],
    best_ser: Optional[SERResult],
    *,
    chunks: int,
    speech_chunks: int,
    duration_sec: float,
) -> AnalyzeResult:
    events = [event for _, event in decisions]
    if decisions:
        top_decision, top = max(decisions, key=lambda d: _ACTION_RANK.get(d[0].action, 0))
        return AnalyzeResult(
            sessionId=session_id,
            eventId=top["id"],
            transcript=" ".join(d.transcript for d, _ in decisions if d.transcript).strip(),
            emotion=top["emotion"],
            toxicity=top["toxicity"],
            severity=top["severity"],
            action=top["action"],
            reason=top_decision.reason,
            events=events,
            chunksAnalyzed=chunks,
            speechChunks=speech_chunks,
            durationSec=round(duration_sec, 3),
        )

    now = datetime.now(timezone.utc).isoformat()
    emotion = best_ser.emotion if best_ser else "neutral"
    reason = (
        "No speech detected." if speech_chunks == 0
        else f"SER never triggered (peak emotion='{emotion}', "
             f"confidence={best_ser.confidence:.2f}). No moderation needed."
    )
    return AnalyzeResult(
        sessionId=session_id,
        eventId="",
        transcript="",
        emotion=EmotionOut(
            emotion={"fearful": "fear", "surprised": "surprise"}.get(emotion, emotion),
            confidence=round(best_ser.confidence, 4) if best_ser else 0.0,
            timestamp=now,
        ),
        toxicity=ToxicityOut(label="unknown", confidence=0.0, timestamp=now, isToxic=False, score=0.0),
        severity="safe",
        action="allow",
        reason=reason,
        events=[],
        chunksAnalyzed=chunks,
        speechChunks=speech_chunks,
        durationSec=round(duration_sec, 3),
    )
