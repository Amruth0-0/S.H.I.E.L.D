"""The moderation decision record shared by the pipeline, database and API."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


# All possible moderation actions.
ModerationAction = str  # "allow" | "warn" | "mask" | "mute" | "flag_for_review"

ALLOWED_ACTIONS = ("allow", "warn", "mask", "mute", "flag_for_review")


@dataclass
class ModerationDecision:
    """Complete, auditable output from the decision engine."""

    action: ModerationAction
    """Moderation action: allow | warn | mask | mute | flag_for_review."""

    reason: str
    """Human-readable explanation of the decision."""

    fusion_score: float
    """Combined emotion+toxicity score used to reach the decision (0–1)."""

    # ── SER inputs ─────────────────────────────────────────────────────────────
    emotion: str
    emotion_confidence: float
    ser_triggered: bool

    # ── ASR inputs ─────────────────────────────────────────────────────────────
    transcript: str
    asr_success: bool
    asr_fallback: bool

    # ── Toxicity inputs ────────────────────────────────────────────────────────
    toxicity_label: str
    toxicity_confidence: float

    # ── Audit metadata ─────────────────────────────────────────────────────────
    session_id: str
    timestamp: float = field(default_factory=time.time)

    # ── Latency breakdown ──────────────────────────────────────────────────────
    ser_latency_ms: float = 0.0
    asr_latency_ms: float = 0.0
    toxicity_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    start_chunk_idx: int = 0
    end_chunk_idx: int = 0
