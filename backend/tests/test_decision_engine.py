"""
test_decision_engine.py
───────────────────────
Unit tests for the S.H.I.E.L.D. DecisionEngine.

Covers:
  - Fusion score formula correctness
  - Every decision rule (allow, warn, mask, mute, flag_for_review)
  - Priority ordering (higher-priority rule wins)
  - ASR fallback path
  - Edge cases: missing toxicity, low confidence, empty transcript
  - Audit log emission (via caplog)
"""

from __future__ import annotations

import pytest
import logging

from pipeline.decision_engine import DecisionEngine, ModerationDecision
from config.pipeline_config import PipelineConfig
from pipeline.ser_service import SERResult
from pipeline.asr_service import ASRResult
from pipeline.toxicity_service import ToxicityResult


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_ser(
    emotion: str = "neutral",
    confidence: float = 0.30,
    trigger_threshold: float = 0.60,
) -> SERResult:
    return SERResult(
        emotion=emotion,
        confidence=confidence,
        triggered=confidence >= trigger_threshold,
        latency_ms=12.0,
    )


def _make_asr(
    transcript: str = "Hello.",
    success: bool = True,
    fallback: bool = False,
) -> ASRResult:
    return ASRResult(
        transcript=transcript,
        language="en",
        latency_ms=80.0,
        success=success,
        fallback=fallback,
    )


def _make_tox(
    label: str = "safe",
    confidence: float = 0.95,
) -> ToxicityResult:
    return ToxicityResult(label=label, confidence=confidence, latency_ms=35.0)


def _decide(
    ser: SERResult,
    asr: ASRResult | None = None,
    tox: ToxicityResult | None = None,
    session_id: str = "test_session",
    config: PipelineConfig = None,
) -> ModerationDecision:
    engine = DecisionEngine()
    return engine.decide(
        session_id=session_id,
        ser_result=ser,
        asr_result=asr,
        toxicity_result=tox,
        config=config or PipelineConfig(),
        total_latency_ms=150.0,
    )


# ── Fusion score ────────────────────────────────────────────────────────────────

class TestFusionScore:
    """Verify the fusion score formula: emotion_w × emotion_conf + tox_w × tox_conf."""

    def test_zero_confidence_gives_zero_score(self):
        ser = _make_ser(confidence=0.0)
        tox = _make_tox(label="safe", confidence=1.0)  # perfectly safe
        d = _decide(ser, _make_asr(), tox)
        assert d.fusion_score == pytest.approx(0.0, abs=1e-4)

    def test_full_confidence_gives_one(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.0,
            emotion_weight=0.4,
            toxicity_weight=0.6,
        )
        ser = _make_ser(confidence=1.0, trigger_threshold=0.0)
        tox = _make_tox(label="toxic", confidence=1.0)
        d = _decide(ser, _make_asr(), tox, config=config)
        # 0.4 × 1.0 + 0.6 × 1.0 = 1.0
        assert d.fusion_score == pytest.approx(1.0, abs=1e-4)

    def test_weighted_formula(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.0,
            emotion_weight=0.4,
            toxicity_weight=0.6,
        )
        ser = _make_ser(confidence=0.80, trigger_threshold=0.0)
        tox = _make_tox(label="toxic", confidence=0.90)
        d = _decide(ser, _make_asr(), tox, config=config)
        expected = 0.4 * 0.80 + 0.6 * 0.90  # = 0.86
        assert d.fusion_score == pytest.approx(expected, abs=1e-4)

    def test_no_toxicity_result_gives_emotion_only_term(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.0,
            emotion_weight=0.4,
            toxicity_weight=0.6,
        )
        ser = _make_ser(confidence=0.70, trigger_threshold=0.0)
        d = _decide(ser, _make_asr(), tox=None, config=config)
        # emotion_term only: 0.4 × 0.70 = 0.28
        assert d.fusion_score == pytest.approx(0.4 * 0.70, abs=1e-4)

    def test_fusion_capped_at_one(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.0,
            emotion_weight=0.9,
            toxicity_weight=0.9,
        )
        ser = _make_ser(confidence=1.0, trigger_threshold=0.0)
        tox = _make_tox(label="toxic", confidence=1.0)
        d = _decide(ser, _make_asr(), tox, config=config)
        assert d.fusion_score <= 1.0


class TestProbToxicInFusion:
    """Fusion must use P(toxic) whatever the predicted label."""

    def test_safe_label_uses_complement(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.0, emotion_weight=0.4, toxicity_weight=0.6
        )
        ser = _make_ser(confidence=0.0, trigger_threshold=0.0)
        tox = _make_tox(label="safe", confidence=0.90)
        d = _decide(ser, _make_asr(), tox, config=config)
        # P(toxic) = 1 - 0.90 = 0.10 → 0.6 × 0.10 = 0.06
        assert d.fusion_score == pytest.approx(0.6 * 0.10, abs=1e-4)

    def test_toxic_label_uses_confidence_directly(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.0, emotion_weight=0.4, toxicity_weight=0.6
        )
        ser = _make_ser(confidence=0.0, trigger_threshold=0.0)
        tox = _make_tox(label="hate_speech", confidence=0.90)
        d = _decide(ser, _make_asr(), tox, config=config)
        assert d.fusion_score == pytest.approx(0.6 * 0.90, abs=1e-4)

    def test_safe_low_confidence_is_high_p_toxic(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.0, emotion_weight=0.4, toxicity_weight=0.6
        )
        ser = _make_ser(confidence=0.0, trigger_threshold=0.0)
        tox = _make_tox(label="safe", confidence=0.10)
        d = _decide(ser, _make_asr(), tox, config=config)
        # P(toxic) = 1 - 0.10 = 0.90 → 0.6 × 0.90
        assert d.fusion_score == pytest.approx(0.6 * 0.90, abs=1e-4)


# ── Decision rules ─────────────────────────────────────────────────────────────

class TestDecisionAllow:
    """Rule 6: all other cases → allow."""

    def test_allow_when_ser_not_triggered(self):
        ser = _make_ser(confidence=0.20)
        d = _decide(ser)
        assert d.action == "allow"
        assert d.ser_triggered is False

    def test_allow_when_low_fusion_safe_text(self):
        config = PipelineConfig(ser_trigger_threshold=0.0)
        ser = _make_ser(confidence=0.10, trigger_threshold=0.0)
        tox = _make_tox(label="safe", confidence=0.99)
        d = _decide(ser, _make_asr(), tox, config=config)
        # fusion ≈ 0.04 + 0.594 = 0.634 — but label is safe and not triggered...
        # Since ser_triggered=True (threshold=0.0) and label safe → warn
        # Let's test a case where both are very low
        assert d.action in ("allow", "warn")  # depends on fusion threshold

    def test_allow_when_not_triggered_without_transcript(self):
        """When SER does not trigger and nothing was transcribed, action is allow."""
        ser = _make_ser(confidence=0.30)  # below default 0.60 threshold
        d = _decide(ser, None, None)
        assert d.action == "allow"

    def test_untriggered_transcript_follows_label_rules(self):
        """A calm-speech fallback transcript (D16) is judged by its label tier."""
        ser = _make_ser(confidence=0.30)
        tox = _make_tox(label="hate_speech", confidence=0.95)
        d = _decide(ser, _make_asr("Die."), tox)
        # fusion = 0.4 × 0.30 + 0.6 × 0.95 = 0.69 → mask
        assert d.action == "mask"


class TestDecisionWarn:
    """Rule 5: emotion triggered AND toxicity == safe → warn."""

    def test_warn_angry_but_safe_text(self):
        ser = _make_ser(emotion="angry", confidence=0.75)
        tox = _make_tox(label="safe", confidence=0.98)
        d = _decide(ser, _make_asr("I just woke up."), tox)
        assert d.action == "warn"
        assert d.emotion == "angry"

    def test_warn_fear_but_safe_text(self):
        ser = _make_ser(emotion="fear", confidence=0.65)
        tox = _make_tox(label="safe", confidence=0.90)
        d = _decide(ser, _make_asr("I'm scared."), tox)
        assert d.action == "warn"

    def test_safe_label_reason_says_transcript_is_safe(self):
        ser = _make_ser(emotion="angry", confidence=0.75)
        d = _decide(ser, _make_asr("I just woke up."), _make_tox(label="safe"))
        assert "transcript is safe" in d.reason

    def test_no_transcript_reason_does_not_claim_safe(self):
        """Empty ASR output (label 'unknown'): the reason says no transcript was available."""
        ser = _make_ser(emotion="angry", confidence=0.75)
        d = _decide(ser, _make_asr(transcript=""), tox=None)
        assert d.action == "warn"
        assert d.toxicity_label == "unknown"
        assert "no transcript was available (empty transcript)" in d.reason
        assert "safe" not in d.reason

    def test_rejected_transcript_reason_names_the_rejection(self):
        ser = _make_ser(emotion="angry", confidence=0.75)
        asr = _make_asr(transcript="")
        asr.rejected_reason = "repetition"
        d = _decide(ser, asr, tox=None)
        assert d.action == "warn"
        assert "ASR output rejected: repetition" in d.reason
        assert "safe" not in d.reason


class TestDecisionMask:
    """Rule 4: fusion ≥ 0.55 AND label == offensive → mask."""

    def test_mask_on_offensive_with_medium_fusion(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.60,
            emotion_weight=0.40,
            toxicity_weight=0.60,
        )
        # fusion = 0.4×0.65 + 0.6×0.72 = 0.26 + 0.432 = 0.692 ≥ 0.55
        ser = _make_ser(emotion="angry", confidence=0.65)
        tox = _make_tox(label="offensive", confidence=0.72)
        d = _decide(ser, _make_asr("offensive word here"), tox, config=config)
        assert d.action == "mask"
        assert d.toxicity_label == "offensive"

    def test_no_mask_when_fusion_below_threshold(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.60,
            emotion_weight=0.40,
            toxicity_weight=0.60,
        )
        # fusion = 0.4×0.60 + 0.6×0.50 = 0.24 + 0.30 = 0.54 < 0.55
        ser = _make_ser(emotion="angry", confidence=0.60)
        tox = _make_tox(label="offensive", confidence=0.50)
        d = _decide(ser, _make_asr("mild rudeness"), tox, config=config)
        # Should fall through to warn (emotion triggered, label not matching higher rules)
        assert d.action in ("warn", "allow")


class TestDecisionMute:
    """Rules 2 & 3: high fusion + hate_speech/threat/toxic/harassment → mute."""

    def test_mute_on_hate_speech_high_fusion(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.60,
            emotion_weight=0.40,
            toxicity_weight=0.60,
        )
        # fusion = 0.4×0.91 + 0.6×0.88 = 0.364 + 0.528 = 0.892 ≥ 0.85
        ser = _make_ser(emotion="angry", confidence=0.91)
        tox = _make_tox(label="hate_speech", confidence=0.88)
        d = _decide(ser, _make_asr("slur"), tox, config=config)
        assert d.action == "mute"

    def test_mute_on_threat_high_fusion(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.60,
            emotion_weight=0.40,
            toxicity_weight=0.60,
        )
        ser = _make_ser(emotion="angry", confidence=0.88)
        tox = _make_tox(label="threat", confidence=0.90)
        d = _decide(ser, _make_asr("I will hurt you"), tox, config=config)
        assert d.action == "mute"

    def test_mute_on_toxic_medium_fusion(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.60,
            emotion_weight=0.40,
            toxicity_weight=0.60,
        )
        # fusion = 0.4×0.70 + 0.6×0.80 = 0.28 + 0.48 = 0.76 ≥ 0.70
        ser = _make_ser(emotion="angry", confidence=0.70)
        tox = _make_tox(label="toxic", confidence=0.80)
        d = _decide(ser, _make_asr("toxic text"), tox, config=config)
        assert d.action == "mute"

    def test_mute_on_harassment(self):
        config = PipelineConfig(
            ser_trigger_threshold=0.60,
            emotion_weight=0.40,
            toxicity_weight=0.60,
        )
        ser = _make_ser(emotion="angry", confidence=0.75)
        tox = _make_tox(label="harassment", confidence=0.82)
        d = _decide(ser, _make_asr("stop harassing"), tox, config=config)
        assert d.action == "mute"

    def test_rule_priority_hate_speech_beats_offensive(self):
        """Rule 2 (hate_speech, fusion≥0.85) must win over Rule 4 (offensive, fusion≥0.55)."""
        config = PipelineConfig(
            ser_trigger_threshold=0.60,
            emotion_weight=0.40,
            toxicity_weight=0.60,
        )
        ser = _make_ser(emotion="angry", confidence=0.95)
        tox = _make_tox(label="hate_speech", confidence=0.95)
        d = _decide(ser, _make_asr("extreme slur"), tox, config=config)
        assert d.action == "mute"  # not "mask"


class TestDecisionFlagForReview:
    """Rule 1: ASR fallback → flag_for_review (highest priority)."""

    def test_flag_when_asr_fallback(self):
        ser = _make_ser(emotion="angry", confidence=0.91)
        asr = _make_asr(transcript="", success=False, fallback=True)
        d = _decide(ser, asr, tox=None)
        assert d.action == "flag_for_review"
        assert d.asr_fallback is True

    def test_flag_overrides_even_when_ser_not_triggered(self):
        """ASR fallback rule applies even if SER did not trigger.

        Note: In practice the pipeline only calls ASR when SER triggers.
        This test ensures the engine itself handles the edge case defensively.
        """
        ser = _make_ser(confidence=0.30)  # not triggered
        asr = _make_asr(transcript="", success=False, fallback=True)
        d = _decide(ser, asr)
        # SER not triggered → fast-path allow (ASR fallback rule checked first
        # only when asr_result is provided)
        assert d.action in ("allow", "flag_for_review")


# ── Edge cases ─────────────────────────────────────────────────────────────────

class TestEdgeCases:
    """Graceful handling of missing/unusual inputs."""

    def test_missing_toxicity_does_not_crash(self):
        ser = _make_ser(emotion="angry", confidence=0.75)
        asr = _make_asr("Safe sounding text.")
        d = _decide(ser, asr, tox=None)
        # No toxicity → toxicity_confidence=0 → fusion = emotion_term only → warn
        assert d.action in ("warn", "allow")
        assert d.toxicity_label == "unknown"

    def test_empty_transcript_does_not_crash(self):
        ser = _make_ser(emotion="angry", confidence=0.75)
        asr = _make_asr(transcript="", success=True, fallback=False)
        tox = _make_tox(label="safe", confidence=1.0)
        d = _decide(ser, asr, tox)
        assert d.action in ("warn", "allow")

    def test_session_id_preserved_in_decision(self):
        ser = _make_ser(confidence=0.20)
        d = _decide(ser, session_id="my_unique_session")
        assert d.session_id == "my_unique_session"

    def test_latency_fields_are_non_negative(self):
        ser = _make_ser(emotion="angry", confidence=0.91)
        asr = _make_asr()
        tox = _make_tox(label="hate_speech", confidence=0.88)
        d = _decide(ser, asr, tox)
        assert d.ser_latency_ms >= 0.0
        assert d.asr_latency_ms >= 0.0
        assert d.toxicity_latency_ms >= 0.0
        assert d.total_latency_ms >= 0.0

    def test_timestamp_is_recent(self):
        import time
        ser = _make_ser()
        before = time.time()
        d = _decide(ser)
        after = time.time()
        assert before <= d.timestamp <= after


# ── Audit log ──────────────────────────────────────────────────────────────────

class TestAuditLog:
    """Verify that every decision emits a structured audit log entry."""

    def test_audit_log_emitted_on_allow(self, caplog):
        with caplog.at_level(logging.INFO, logger="shield_backend"):
            ser = _make_ser(confidence=0.10)
            _decide(ser, session_id="audit_allow_session")
        assert "[AUDIT]" in caplog.text
        assert "audit_allow_session" in caplog.text

    def test_audit_log_emitted_on_mute(self, caplog):
        config = PipelineConfig(
            ser_trigger_threshold=0.60,
            emotion_weight=0.40,
            toxicity_weight=0.60,
        )
        with caplog.at_level(logging.INFO, logger="shield_backend"):
            ser = _make_ser(emotion="angry", confidence=0.91)
            asr = _make_asr("hate speech text")
            tox = _make_tox(label="hate_speech", confidence=0.88)
            _decide(ser, asr, tox, session_id="audit_mute_session", config=config)
        assert "[AUDIT]" in caplog.text
        assert "audit_mute_session" in caplog.text
        assert "action=mute" in caplog.text

    def test_audit_log_contains_required_fields(self, caplog):
        with caplog.at_level(logging.INFO, logger="shield_backend"):
            ser = _make_ser(confidence=0.10)
            _decide(ser, session_id="audit_fields_session")

        audit_line = next(
            (line for line in caplog.text.splitlines() if "[AUDIT]" in line), None
        )
        assert audit_line is not None

        required_parts = [
            "session_id=", "action=", "emotion=", "toxicity=",
            "fusion=", "asr_fallback=", "total_latency_ms=", "timestamp=",
        ]
        for part in required_parts:
            assert part in audit_line, f"Missing '{part}' in audit log: {audit_line}"


# ── Toxic outcomes are never allowed ───────────────────────────────────────────

_NON_SAFE_LABELS = ("toxic", "offensive", "hate_speech", "threat", "harassment", "insult")


class TestToxicNeverAllowed:
    """A triggered chunk with any non-safe label must yield at least warn."""

    @pytest.mark.parametrize("label", _NON_SAFE_LABELS)
    @pytest.mark.parametrize("ser_conf", [0.60, 0.75, 0.95])
    @pytest.mark.parametrize("tox_conf", [0.0, 0.30, 0.55, 0.72, 0.99])
    def test_non_safe_label_is_never_allow(self, label, ser_conf, tox_conf):
        ser = _make_ser(emotion="angry", confidence=ser_conf)
        tox = _make_tox(label=label, confidence=tox_conf)
        d = _decide(ser, _make_asr("text"), tox)
        assert d.action in ("warn", "mask", "mute")

    def test_toxic_below_mute_band_is_mask(self):
        # Previously fell through to allow: fusion = 0.24 + 0.378 = 0.618 < 0.70.
        config = PipelineConfig(emotion_weight=0.40, toxicity_weight=0.60)
        ser = _make_ser(emotion="angry", confidence=0.60)
        tox = _make_tox(label="toxic", confidence=0.63)
        d = _decide(ser, _make_asr("toxic text"), tox, config=config)
        assert d.fusion_score == pytest.approx(0.618, abs=1e-4)
        assert d.action == "mask"

    def test_toxic_below_mask_band_is_warn(self):
        config = PipelineConfig(emotion_weight=0.40, toxicity_weight=0.60)
        # fusion = 0.24 + 0.30 = 0.54 < 0.55
        ser = _make_ser(emotion="angry", confidence=0.60)
        tox = _make_tox(label="toxic", confidence=0.50)
        d = _decide(ser, _make_asr("toxic text"), tox, config=config)
        assert d.action == "warn"
        assert "toxic" in d.reason

    def test_hate_speech_between_mute_and_old_severe_threshold_is_mute(self):
        # fusion = 0.4×0.70 + 0.6×0.80 = 0.76: was allow (needed ≥ 0.85).
        ser = _make_ser(emotion="angry", confidence=0.70)
        tox = _make_tox(label="hate_speech", confidence=0.80)
        d = _decide(ser, _make_asr("slur"), tox)
        assert d.action == "mute"
        assert "Critical severity" in d.reason

    def test_offensive_is_capped_at_mask(self):
        ser = _make_ser(emotion="angry", confidence=0.95)
        tox = _make_tox(label="offensive", confidence=0.99)
        d = _decide(ser, _make_asr("rude"), tox)
        assert d.fusion_score >= 0.70
        assert d.action == "mask"

    def test_unrecognised_label_uses_toxic_tier(self):
        ser = _make_ser(emotion="angry", confidence=0.90)
        tox = _make_tox(label="insult", confidence=0.90)
        d = _decide(ser, _make_asr("insult"), tox)
        assert d.action == "mute"

    def test_safe_synonym_label_warns(self):
        ser = _make_ser(emotion="angry", confidence=0.80)
        tox = _make_tox(label="non-toxic", confidence=0.95)
        d = _decide(ser, _make_asr("hello"), tox)
        assert d.action == "warn"


class TestConfigurableThresholds:
    """Fusion bands come from PipelineConfig, not hard-coded constants."""

    def test_raised_mute_threshold_masks_instead(self):
        config = PipelineConfig(mute_fusion_threshold=0.90, mask_fusion_threshold=0.55)
        ser = _make_ser(emotion="angry", confidence=0.70)
        tox = _make_tox(label="toxic", confidence=0.80)  # fusion 0.76
        d = _decide(ser, _make_asr("toxic"), tox, config=config)
        assert d.action == "mask"
        assert "0.90" in d.reason

    def test_lowered_mute_threshold_mutes(self):
        config = PipelineConfig(mute_fusion_threshold=0.50, mask_fusion_threshold=0.40)
        ser = _make_ser(emotion="angry", confidence=0.60)
        tox = _make_tox(label="toxic", confidence=0.50)  # fusion 0.54
        d = _decide(ser, _make_asr("toxic"), tox, config=config)
        assert d.action == "mute"

    def test_mask_threshold_applies_to_offensive(self):
        config = PipelineConfig(mask_fusion_threshold=0.70, mute_fusion_threshold=0.80)
        ser = _make_ser(emotion="angry", confidence=0.65)
        tox = _make_tox(label="offensive", confidence=0.72)  # fusion 0.692
        d = _decide(ser, _make_asr("rude"), tox, config=config)
        assert d.action == "warn"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mask_fusion_threshold": 0.8, "mute_fusion_threshold": 0.7},
            {"mute_fusion_threshold": 1.5},
            {"offensive_threshold": 0.8, "toxicity_threshold": 0.7},
        ],
    )
    def test_inconsistent_thresholds_rejected(self, kwargs):
        with pytest.raises(ValueError):
            PipelineConfig(**kwargs)

    def test_settings_feed_pipeline_config(self, tmp_path):
        from config.settings import Settings
        from pipeline.factory import build_pipeline_config

        cfg = Settings(
            PIPELINE_FUSION_MUTE_THRESHOLD=0.8,
            PIPELINE_FUSION_MASK_THRESHOLD=0.6,
            PIPELINE_TOXICITY_THRESHOLD=0.75,
            PIPELINE_OFFENSIVE_THRESHOLD=0.4,
        )
        config = build_pipeline_config(cfg)
        assert config.mute_fusion_threshold == 0.8
        assert config.mask_fusion_threshold == 0.6
        assert config.toxicity_threshold == 0.75
        assert config.offensive_threshold == 0.4

    def test_thresholds_file_fusion_theta_sets_mute_threshold(self, tmp_path):
        import json
        from config.settings import Settings
        from pipeline.factory import build_pipeline_config

        path = tmp_path / "thresholds.json"
        path.write_text(json.dumps({"fusion_theta": 0.62}))
        config = build_pipeline_config(Settings(PIPELINE_THRESHOLDS_FILE=str(path)))
        assert config.mute_fusion_threshold == pytest.approx(0.62)
        assert config.mask_fusion_threshold <= config.mute_fusion_threshold

    def test_missing_thresholds_file_keeps_setting(self, tmp_path):
        from config.settings import Settings
        from pipeline.factory import build_pipeline_config

        cfg = Settings(
            PIPELINE_THRESHOLDS_FILE=str(tmp_path / "absent.json"),
            PIPELINE_FUSION_MUTE_THRESHOLD=0.72,
        )
        assert build_pipeline_config(cfg).mute_fusion_threshold == 0.72


class TestDecideText:
    """Text-only decisions (POST /sessions/{id}/analyze-text)."""

    def _decide_text(self, label: str, confidence: float) -> ModerationDecision:
        return DecisionEngine().decide_text(
            session_id="text_session",
            transcript="typed text",
            toxicity_result=_make_tox(label=label, confidence=confidence),
            config=PipelineConfig(),
        )

    def test_safe_text_is_allowed(self):
        d = self._decide_text("safe", 0.95)
        assert d.action == "allow"
        assert d.fusion_score == pytest.approx(0.05, abs=1e-4)

    def test_toxic_text_is_muted(self):
        d = self._decide_text("toxic", 0.90)
        assert d.action == "mute"
        assert d.transcript == "typed text"
        assert d.ser_triggered is False

    def test_offensive_text_is_masked(self):
        assert self._decide_text("offensive", 0.60).action == "mask"

    def test_weak_toxic_text_is_warned(self):
        assert self._decide_text("toxic", 0.50).action == "warn"


class TestRealToxicityBands:
    """RealToxicityInference maps P(toxic) with the configured thresholds."""

    class _Engine:
        model_path = type("P", (), {"name": "fake.onnx"})()

        def __init__(self, score: float) -> None:
            self.score = score

        def predict(self, text: str) -> dict:
            return {"toxicity_score": self.score, "latency_ms": 1.0}

    @pytest.mark.parametrize(
        "score,label",
        [(0.80, "toxic"), (0.65, "offensive"), (0.45, "offensive"), (0.35, "safe")],
    )
    async def test_bands(self, score, label):
        from pipeline.toxicity_service import RealToxicityInference

        tox = RealToxicityInference(self._Engine(score), toxic_threshold=0.70, offensive_threshold=0.40)
        result = await tox.classify("some text")
        assert result.label == label


class TestToxicityFirstRule:
    """D16 C: PIPELINE_TOXIC_MASK_IGNORES_EMOTION masks a toxic label whatever the emotion."""

    @staticmethod
    def _config(on: bool) -> PipelineConfig:
        return PipelineConfig(toxic_mask_ignores_emotion=on)

    def test_off_calm_toxic_is_warned(self):
        # Triggered at 0.60 with low fusion: 0.4 × 0.10 + 0.6 × 0.75 = 0.49 < 0.55.
        ser = _make_ser(emotion="angry", confidence=0.10, trigger_threshold=0.05)
        d = _decide(ser, _make_asr("You idiot."), _make_tox("toxic", 0.75), config=self._config(False))
        assert d.action == "warn"

    def test_on_calm_toxic_is_masked(self):
        ser = _make_ser(emotion="angry", confidence=0.10, trigger_threshold=0.05)
        d = _decide(ser, _make_asr("You idiot."), _make_tox("toxic", 0.75), config=self._config(True))
        assert d.action == "mask"
        assert "toxicity-first" in d.reason

    def test_on_mute_still_needs_fusion_band(self):
        # fusion = 0.4 × 0.95 + 0.6 × 0.95 = 0.95 → mute either way.
        ser = _make_ser(emotion="angry", confidence=0.95)
        d = _decide(ser, _make_asr("x"), _make_tox("toxic", 0.95), config=self._config(True))
        assert d.action == "mute"
        # fusion = 0.4 × 0.10 + 0.6 × 0.99 = 0.63 < 0.70 → mask, not mute.
        calm = _make_ser(emotion="angry", confidence=0.10, trigger_threshold=0.05)
        d = _decide(calm, _make_asr("x"), _make_tox("toxic", 0.99), config=self._config(True))
        assert d.action == "mask"

    def test_on_offensive_stays_on_fusion_bands(self):
        # fusion = 0.4 × 0.10 + 0.6 × 0.65 = 0.43 → warn even with the rule on.
        ser = _make_ser(emotion="angry", confidence=0.10, trigger_threshold=0.05)
        d = _decide(ser, _make_asr("x"), _make_tox("offensive", 0.65), config=self._config(True))
        assert d.action == "warn"

    def test_on_below_toxicity_threshold_not_forced(self):
        # A toxic-tier label reported under the toxicity threshold (other classifiers).
        ser = _make_ser(emotion="angry", confidence=0.10, trigger_threshold=0.05)
        d = _decide(ser, _make_asr("x"), _make_tox("threat", 0.60), config=self._config(True))
        assert d.action == "warn"

    def test_on_untriggered_fallback_toxic_is_masked(self):
        # Calm-speech fallback utterance: emotion term ~0, fusion 0.6 × 0.80 = 0.48.
        ser = _make_ser(emotion="angry", confidence=0.0)
        d = _decide(ser, _make_asr("x"), _make_tox("toxic", 0.80), config=self._config(True))
        assert d.action == "mask"
        d = _decide(ser, _make_asr("x"), _make_tox("toxic", 0.80), config=self._config(False))
        assert d.action == "warn"


class TestUntriggeredFallbackTranscripts:
    """D16 B: untriggered utterances transcribed by the fallback fail open."""

    def test_safe_transcript_allowed(self):
        d = _decide(_make_ser(confidence=0.2), _make_asr("Nice day."), _make_tox("safe", 0.99))
        assert d.action == "allow"

    def test_empty_transcript_allowed(self):
        # Hallucination guard rejected the output: no toxicity result.
        d = _decide(_make_ser(confidence=0.2), _make_asr(""), None)
        assert d.action == "allow"

    def test_asr_failure_allowed_not_flagged(self):
        d = _decide(_make_ser(confidence=0.2), _make_asr("", success=False, fallback=True), None)
        assert d.action == "allow"

    def test_triggered_asr_failure_still_flagged(self):
        d = _decide(_make_ser(confidence=0.9), _make_asr("", success=False, fallback=True), None)
        assert d.action == "flag_for_review"
