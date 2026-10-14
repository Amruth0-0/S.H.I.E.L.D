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
 1. ASR fallback                         → flag_for_review (transcription failed)
 2. SER did not trigger, no transcript   → allow           (fast path)
 3. toxic-tier label   (toxic, harassment, hate_speech, threat, or any
    unrecognised non-safe label)
        fusion ≥ mute_fusion_threshold   → mute
        fusion ≥ mask_fusion_threshold   → mask
        P(toxic) ≥ toxicity_threshold and
        toxic_mask_ignores_emotion       → mask            (toxicity-first, D16)
        otherwise                        → warn
 4. offensive label
        fusion ≥ mask_fusion_threshold   → mask
        otherwise                        → warn
 5. safe / unknown label (emotion triggered) → warn

Untriggered utterances transcribed by the calm-speech ASR fallback
(``PIPELINE_ASR_FALLBACK``, D16) reach rules 3–4 with a transcript; their
emotion term is the strongest aggression probability, which is below the SER
trigger.  If their transcription fails, or the transcript is empty or safe, the
action is ``allow``, as if they had never been transcribed.

A toxic or offensive label therefore never yields ``allow``.  The real
classifier is binary (P(toxic)); RealToxicityInference maps its score onto
``toxic`` / ``offensive`` / ``safe`` using ``toxicity_threshold`` and
``offensive_threshold``, so rules 3–5 cover everything it can produce, while
multi-class labels (hate_speech, threat, harassment) from other classifiers
fall into the toxic tier.

All thresholds and weights are injected via PipelineConfig (see
``PIPELINE_FUSION_MUTE_THRESHOLD`` / ``PIPELINE_FUSION_MASK_THRESHOLD`` and
``PIPELINE_THRESHOLDS_FILE`` in app/config.py).

Text-only decisions (:meth:`DecisionEngine.decide_text`, used by
``POST /sessions/{id}/analyze-text``) have no audio, so fusion is P(toxic)
alone and a safe label is ``allow`` rather than ``warn``.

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

# Labels capped at ``mask``; every other non-safe label is in the toxic tier.
_OFFENSIVE_LABELS = {"offensive"}

# Toxic-tier labels reported as critical in the decision reason.
_SEVERE_LABELS = {"hate_speech", "threat"}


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

    def decide_text(
        self,
        session_id: str,
        transcript: str,
        toxicity_result: ToxicityResult,
        config: PipelineConfig = default_pipeline_config,
        total_latency_ms: float = 0.0,
    ) -> ModerationDecision:
        """Decide on typed text alone (no audio, so no SER or ASR stage).

        Fusion is P(toxic): with no emotion signal the toxicity term carries
        the full weight.  Non-safe labels follow the same tier rules as audio
        (never ``allow``); a safe label is ``allow``.
        """
        fusion_score = _prob_toxic(toxicity_result)
        context = (
            f"text-only, toxicity='{toxicity_result.label}' "
            f"({toxicity_result.confidence:.2f}), fusion={fusion_score:.2f}"
        )
        action, reason = self._label_rules(
            toxicity_result.label, fusion_score, config, context, prob_toxic=fusion_score
        ) or ("allow", f"Text classified as safe: {context}.")

        decision = ModerationDecision(
            action=action,
            reason=reason,
            fusion_score=round(fusion_score, 4),
            emotion="neutral",
            emotion_confidence=0.0,
            ser_triggered=False,
            transcript=transcript,
            asr_success=True,
            asr_fallback=False,
            toxicity_label=toxicity_result.label,
            toxicity_confidence=round(toxicity_result.confidence, 4),
            session_id=session_id,
            timestamp=time.time(),
            toxicity_latency_ms=round(toxicity_result.latency_ms, 2),
            total_latency_ms=round(total_latency_ms, 2),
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

        not_triggered = (
            "allow",
            f"SER did not trigger (emotion='{ser_result.emotion}', "
            f"confidence={ser_result.confidence:.2f}). No moderation needed.",
        )

        # ── Rule 1: ASR failure fallback ───────────────────────────────────────
        if asr_result is not None and asr_result.fallback:
            if not ser_result.triggered:
                # Calm-speech fallback (D16): fail open, as without the fallback.
                return not_triggered
            return (
                "flag_for_review",
                "Transcription failed. Audio flagged for human review.",
            )

        # ── Rule 2: SER did not trigger — fast-path allow ─────────────────────
        # A calm-speech fallback transcript (D16) still goes through rules 3–4.
        if not ser_result.triggered and toxicity_result is None:
            return not_triggered

        # ── Rules 3–5: toxicity label tiers ────────────────────────────────────
        label = toxicity_result.label if toxicity_result else "unknown"
        context = (
            f"emotion='{ser_result.emotion}' ({ser_result.confidence:.2f}), "
            f"toxicity='{label}' "
            f"({toxicity_result.confidence if toxicity_result else 0.0:.2f}), "
            f"fusion={fusion_score:.2f}"
        )
        decided = self._label_rules(
            label, fusion_score, config, context,
            prob_toxic=_prob_toxic(toxicity_result) if toxicity_result else 0.0,
        )
        if decided is not None:
            return decided
        if not ser_result.triggered:
            return (
                "allow",
                f"Calm-speech transcript classified as safe: {context}. No moderation needed.",
            )

        emotion = (
            f"Elevated emotion detected ('{ser_result.emotion}', "
            f"confidence={ser_result.confidence:.2f})"
        )
        if label.strip().lower() == "unknown":
            # Empty or rejected ASR output: nothing was classified, so the
            # reason must not call the speech safe.
            why = (
                f"ASR output rejected: {asr_result.rejected_reason}"
                if asr_result is not None and asr_result.rejected_reason
                else "empty transcript"
            )
            return (
                "warn",
                f"{emotion}; no transcript was available ({why}), so the text "
                "was not checked. Warning issued on emotion alone.",
            )
        return ("warn", f"{emotion}, but transcript is safe. Warning issued.")

    @staticmethod
    def _label_rules(
        label: str,
        fusion_score: float,
        config: PipelineConfig,
        context: str,
        prob_toxic: float = 0.0,
    ) -> Optional[tuple[ModerationAction, str]]:
        """Rules 3–4: action for a non-safe label, or None for safe/unknown labels.

        Never returns ``allow``: the weakest outcome for flagged text is ``warn``.
        With ``config.toxic_mask_ignores_emotion`` a toxic-tier label at
        ``prob_toxic >= config.toxicity_threshold`` is masked at least.
        """
        normalised = label.strip().lower()
        if normalised in _SAFE_LABELS or normalised == "unknown":
            return None

        if normalised in _OFFENSIVE_LABELS:
            if fusion_score >= config.mask_fusion_threshold:
                return "mask", f"Offensive language detected: {context}. Masking offensive words."
            return (
                "warn",
                f"Offensive language below the mask threshold "
                f"({config.mask_fusion_threshold:.2f}): {context}. Warning issued.",
            )

        severity = "Critical severity" if normalised in _SEVERE_LABELS else "Toxic language"
        if fusion_score >= config.mute_fusion_threshold:
            return "mute", f"{severity} detected: {context}. Muting."
        if fusion_score >= config.mask_fusion_threshold:
            return (
                "mask",
                f"{severity} detected below the mute threshold "
                f"({config.mute_fusion_threshold:.2f}): {context}. Masking.",
            )
        if config.toxic_mask_ignores_emotion and prob_toxic >= config.toxicity_threshold:
            return (
                "mask",
                f"{severity} detected (P(toxic) >= {config.toxicity_threshold:.2f}) "
                f"below the mask threshold: {context}. Masking (toxicity-first).",
            )
        return (
            "warn",
            f"{severity} detected below the mask threshold "
            f"({config.mask_fusion_threshold:.2f}): {context}. Warning issued.",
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
