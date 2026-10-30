"""
views/moderation_events.py
────────────────────────
Serialises moderation decisions into the frontend ``ModerationEvent`` shape
(frontend/src/types/index.ts, PIPELINE_MAP.md §4).

Used by the live ``moderation_event`` WebSocket message, by
``GET /sessions/{id}/events`` (persisted Decision rows) and by
``POST /sessions/{id}/analyze``.  Accepts anything with the ModerationDecision
attribute names — the dataclass or a ``models.tables.Decision`` row.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from config.settings import settings

# Frontend vocabulary (frontend/src/types/index.ts) differs from model labels.
_FRONTEND_EMOTION = {"fearful": "fear", "surprised": "surprise"}
_FRONTEND_ACTION = {"flag_for_review": "flag"}
_SEVERITY = {"allow": "safe", "warn": "warn", "mask": "flag", "flag_for_review": "flag", "mute": "mute"}

# Duration of one absolute shell seq (250 ms slot).
SLOT_SECONDS = settings.step_bytes / settings.bytes_per_sample / settings.SAMPLE_RATE


def toxicity_score(label: str, confidence: float) -> float:
    """P(toxic) from a label and that label's confidence.

    ``toxicity_confidence`` is the confidence of the predicted label, so for
    ``safe`` it is 1 - P(toxic) (pipeline/toxicity_service.py); ``unknown``
    means no transcript was scored.
    """
    if label == "unknown":
        return 0.0
    if label == "safe":
        return round(1.0 - confidence, 4)
    return confidence


def moderation_event_payload(
    record: Any,
    *,
    event_id: str,
    start_sec: float,
    end_sec: float,
    chunk_id: Optional[str] = None,
) -> dict:
    """Return the ``ModerationEvent`` dict for a decision or persisted Decision row."""
    timestamp = datetime.fromtimestamp(record.timestamp, tz=timezone.utc).isoformat()
    is_toxic = record.toxicity_label not in ("safe", "unknown")
    return {
        "id": event_id,
        "sessionId": record.session_id,
        "timestamp": timestamp,
        "emotion": {
            "emotion": _FRONTEND_EMOTION.get(record.emotion, record.emotion),
            "confidence": record.emotion_confidence,
            "timestamp": timestamp,
        },
        "toxicity": {
            "label": record.toxicity_label,
            "confidence": record.toxicity_confidence,
            "timestamp": timestamp,
            "isToxic": is_toxic,
            "score": toxicity_score(record.toxicity_label, record.toxicity_confidence),
        },
        "transcript": record.transcript,
        "severity": _SEVERITY.get(record.action, "flag"),
        "action": _FRONTEND_ACTION.get(record.action, record.action),
        "reason": record.reason,
        "fusionScore": record.fusion_score,
        "latencyMs": record.total_latency_ms,
        "chunkId": chunk_id,
        "startSec": round(start_sec, 3),
        "endSec": round(end_sec, 3),
    }


def transcript_payload(
    record: Any,
    *,
    start_sec: float,
    end_sec: float,
    event_id: Optional[str] = None,
    persisted: bool = False,
    untriggered: bool = False,
    partial: bool = False,
) -> dict:
    """Payload of the live ``transcript`` message (frontend ``TranscriptEvent``, D22).

    One per transcribed window, clean or not; ``id`` is the window's first
    seq, which no other window of the session starts at.  ``eventId`` is the matching
    ``moderation_event`` id (None when the window was not emitted as one);
    ``persisted`` says whether the text was stored.  ``partial`` lines (D23)
    are the open utterance so far; the whole-utterance line has the same ``id``
    and replaces them.
    """
    timestamp = datetime.fromtimestamp(record.timestamp, tz=timezone.utc).isoformat()
    return {
        "id": f"{record.session_id}:{record.start_chunk_idx}",
        "sessionId": record.session_id,
        "timestamp": timestamp,
        "text": record.transcript,
        "action": _FRONTEND_ACTION.get(record.action, record.action),
        "severity": _SEVERITY.get(record.action, "flag"),
        "toxicityScore": toxicity_score(record.toxicity_label, record.toxicity_confidence),
        "startSec": round(start_sec, 3),
        "endSec": round(end_sec, 3),
        "startChunkIdx": record.start_chunk_idx,
        "endChunkIdx": record.end_chunk_idx,
        "eventId": event_id,
        "persisted": persisted,
        "untriggered": untriggered,
        "partial": partial,
    }


def decision_row_event(row: Any) -> dict:
    """``ModerationEvent`` for a persisted Decision row; times derive from its slot range."""
    return moderation_event_payload(
        row,
        event_id=str(row.id),
        start_sec=row.start_chunk_idx * SLOT_SECONDS,
        end_sec=(row.end_chunk_idx + 1) * SLOT_SECONDS,
    )


def processing_status_message(stage: str, session_id: str, chunk_index: int, elapsed_ms: float) -> dict:
    """``processing_status`` WebSocket message (frontend ``ProcessingStatusEvent``)."""
    return {
        "type": "processing_status",
        "payload": {
            "stage": stage,
            "sessionId": session_id,
            "chunkIndex": chunk_index,
            "elapsedMs": round(elapsed_ms, 1),
        },
    }
