"""
decision_engine.py
──────────────────
Rule-based moderation decision engine for the S.H.I.E.L.D. pipeline.

Design
──────
Rather than checking emotion and toxicity thresholds independently (which
makes borderline cases hard to reason about), the engine first computes a
single **fusion score**:

    fusion = emotion_weight × emotion_confidence
           + toxicity_weight × toxicity_confidence

This score captures combined severity.  Decision rules are then evaluated in
strict priority order against the fusion score and toxicity label.

Decision rules (highest → lowest priority)
──────────────────────────────────────────
 1. ASR fallback        → flag_for_review  (transcription failed)
 2. fusion ≥ 0.85 AND label in {hate_speech, threat}   → mute
 3. fusion ≥ 0.70 AND label in {toxic, harassment}     → mute
 4. fusion ≥ 0.55 AND label in {offensive}             → mask
 5. emotion triggered  AND label == safe               → warn
 6. default                                            → allow

All thresholds and weights are injected via PipelineConfig.

Audit logging
─────────────
Every decision emits a structured audit log entry via Python's standard
logging module for the "Logging & Audit" stage in the system architecture.

Responsibilities
────────────────
- Combine model signals into a single decision
- Produce an explainable reason string
- Emit an audit log entry per decision
- Remain independent of ML model internals
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from app.logger import logger
from pipeline.pipeline_config import PipelineConfig, default_pipeline_config
from pipeline.ser_service import SERResult
from pipeline.asr_service import ASRResult
from pipeline.toxicity_service import ToxicityResult


# ── Output contract ────────────────────────────────────────────────────────────

# All possible moderation actions.
ModerationAction = str  # "allow" | "warn" | "mask" | "mute" | "flag_for_review"

ALLOWED_ACTIONS = ("allow", "warn", "mask", "mute", "flag_for_review")

_SAFE_LABELS = {"safe", "non-toxic", "non_toxic", "neither", "neutral"}


def _prob_toxic(toxicity_result: ToxicityResult) -> float:
    """Return P(toxic) whatever the predicted label.

    A high-confidence ``safe`` prediction means the probability the content
    is toxic is *low*, so the toxicity term must be ``1 - confidence``; for
    directly toxic labels the reported confidence already is P(toxic).
    """
    label = toxicity_result.label.strip().lower()
    if label in _SAFE_LABELS:
        return max(0.0, min(1.0, 1.0 - toxicity_result.confidence))
    return max(0.0, min(1.0, toxicity_result.confidence))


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


# ── Decision engine ────────────────────────────────────────────────────────────

class DecisionEngine:
    """Configurable rule-based moderation decision engine.

    Usage::

        engine = DecisionEngine()
        decision = engine.decide(
            session_id="abc123",
            ser_result=ser,
            asr_result=asr,
            toxicity_result=toxicity,
            config=pipeline_config,
            total_latency_ms=430.5,
        )
    """

    def __init__(self) -> None:
        logger.info("[DecisionEngine] Initialised.")

    # ── Public API ─────────────────────────────────────────────────────────────

    def decide(
        self,
        session_id: str,
        ser_result: SERResult,
        asr_result: Optional[ASRResult],
        toxicity_result: Optional[ToxicityResult],
        config: PipelineConfig = default_pipeline_config,
        total_latency_ms: float = 0.0,
        start_chunk_idx: int = 0,
        end_chunk_idx: int = 0,
    ) -> ModerationDecision:
        """Combine model outputs into a single moderation decision.

        Args:
            session_id:       Active session identifier for audit logging.
            ser_result:       Output from the SER stage.
            asr_result:       Output from the ASR stage, or None when SER did
                              not trigger (short-circuit allow path).
            toxicity_result:  Output from the toxicity classifier, or None when
                              ASR failed or SER did not trigger.
            config:           Pipeline configuration (thresholds, weights).
            total_latency_ms: End-to-end wall-clock time for the full pipeline.

        Returns:
            ModerationDecision with action, reason, and full audit trail.
        """
        fusion_score = self._compute_fusion_score(
            ser_result=ser_result,
            toxicity_result=toxicity_result,
            config=config,
        )

        action, reason = self._apply_rules(
            fusion_score=fusion_score,
            ser_result=ser_result,
            asr_result=asr_result,
            toxicity_result=toxicity_result,
            config=config,
        )

        decision = ModerationDecision(
            action=action,
            reason=reason,
            fusion_score=round(fusion_score, 4),
            # SER
            emotion=ser_result.emotion,
            emotion_confidence=round(ser_result.confidence, 4),
            ser_triggered=ser_result.triggered,
            # ASR
            transcript=asr_result.transcript if asr_result else "",
            asr_success=asr_result.success if asr_result else False,
            asr_fallback=asr_result.fallback if asr_result else False,
            # Toxicity
            toxicity_label=toxicity_result.label if toxicity_result else "unknown",
            toxicity_confidence=round(toxicity_result.confidence, 4) if toxicity_result else 0.0,
            # Audit
            session_id=session_id,
            timestamp=time.time(),
            # Latencies
            ser_latency_ms=round(ser_result.latency_ms, 2),
            asr_latency_ms=round(asr_result.latency_ms, 2) if asr_result else 0.0,
            toxicity_latency_ms=round(toxicity_result.latency_ms, 2) if toxicity_result else 0.0,
            total_latency_ms=round(total_latency_ms, 2),
            start_chunk_idx=start_chunk_idx,
            end_chunk_idx=end_chunk_idx,
        )

        self._emit_audit_log(decision)
        return decision

    # ── Private helpers ────────────────────────────────────────────────────────

    def _compute_fusion_score(
        self,
        ser_result: SERResult,
        toxicity_result: Optional[ToxicityResult],
        config: PipelineConfig,
    ) -> float:
        """Compute the weighted fusion score.

        fusion = emotion_weight × emotion_confidence
               + toxicity_weight × toxicity_confidence

        When toxicity_result is absent (SER did not trigger or ASR failed),
        the toxicity term contributes 0 — the score is driven solely by
        emotion confidence scaled by its weight.
        """
        emotion_term = config.emotion_weight * ser_result.confidence
        toxicity_term = (
            config.toxicity_weight * _prob_toxic(toxicity_result)
            if toxicity_result is not None
            else 0.0
        )
        return min(1.0, emotion_term + toxicity_term)

    def _apply_rules(
        self,
        fusion_score: float,
        ser_result: SERResult,
        asr_result: Optional[ASRResult],
        toxicity_result: Optional[ToxicityResult],
        config: PipelineConfig,
    ) -> tuple[ModerationAction, str]:
        """Evaluate rules in priority order and return (action, reason)."""

        # ── Rule 1: ASR failure fallback ───────────────────────────────────────
        if asr_result is not None and asr_result.fallback:
            return (
                "flag_for_review",
                "Transcription failed. Audio flagged for human review.",
            )

        # ── Short-circuit: SER did not trigger ─────────────────────────────────
        if not ser_result.triggered:
            return (
                "allow",
                f"Emotion confidence ({ser_result.confidence:.2f}) below trigger "
                f"threshold ({config.ser_trigger_threshold:.2f}). No moderation needed.",
            )

        # ── Toxicity label shorthand ───────────────────────────────────────────
        label = toxicity_result.label if toxicity_result else "unknown"

        # ── Rule 2: Severe content — mute ─────────────────────────────────────
        if fusion_score >= 0.85 and label in {"hate_speech", "threat"}:
            return (
                "mute",
                f"Critical severity detected: emotion='{ser_result.emotion}' "
                f"({ser_result.confidence:.2f}), toxicity='{label}' "
                f"({toxicity_result.confidence:.2f}), fusion={fusion_score:.2f}.",
            )

        # ── Rule 3: High toxicity — mute ──────────────────────────────────────
        if fusion_score >= 0.70 and label in {"toxic", "harassment"}:
            return (
                "mute",
                f"High anger and toxic language detected: emotion='{ser_result.emotion}' "
                f"({ser_result.confidence:.2f}), toxicity='{label}' "
                f"({toxicity_result.confidence:.2f}), fusion={fusion_score:.2f}.",
            )

        # ── Rule 4: Moderate offensiveness — mask ─────────────────────────────
        if fusion_score >= 0.55 and label in {"offensive"}:
            return (
                "mask",
                f"Offensive language detected: emotion='{ser_result.emotion}' "
                f"({ser_result.confidence:.2f}), toxicity='{label}' "
                f"({toxicity_result.confidence:.2f}), fusion={fusion_score:.2f}. "
                "Masking offensive words.",
            )

        # ── Rule 5: Emotion triggered but content is safe — warn ──────────────
        if ser_result.triggered and label in {"safe", "unknown"}:
            return (
                "warn",
                f"Elevated emotion detected ('{ser_result.emotion}', "
                f"confidence={ser_result.confidence:.2f}), but transcript is safe. "
                "Warning issued.",
            )

        # ── Rule 6: Default — allow ────────────────────────────────────────────
        return (
            "allow",
            f"No actionable risk detected: fusion={fusion_score:.2f}, "
            f"toxicity='{label}'.",
        )

    def _emit_audit_log(self, decision: ModerationDecision) -> None:
        """Emit a structured audit log entry for every moderation decision.

        This feeds the Logging & Audit stage described in the system architecture
        and provides the data needed for false-positive analysis in Phase 1.
        """
        logger.info(
            "[AUDIT] moderation_decision | "
            f"session_id={decision.session_id} | "
            f"action={decision.action} | "
            f"emotion={decision.emotion} ({decision.emotion_confidence:.3f}) | "
            f"toxicity={decision.toxicity_label} ({decision.toxicity_confidence:.3f}) | "
            f"fusion={decision.fusion_score:.3f} | "
            f"asr_fallback={decision.asr_fallback} | "
            f"total_latency_ms={decision.total_latency_ms:.1f} | "
            f"timestamp={decision.timestamp:.3f}"
        )


# Module-level singleton — shared by the pipeline and routes.
decision_engine = DecisionEngine()
