"""
pipeline_config.py
──────────────────
Typed configuration dataclass for the S.H.I.E.L.D. moderation pipeline.

Reads defaults from the global Settings object so every threshold is
controllable via environment variables.  Tests can construct a custom
PipelineConfig to exercise non-default thresholds without mutating the
global settings singleton.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import settings


@dataclass
class PipelineConfig:
    """All tunable parameters for the moderation pipeline."""

    # ── SER stage ────────────────────────────────────────────────────────────
    ser_trigger_threshold: float = settings.PIPELINE_SER_TRIGGER_THRESHOLD
    """Minimum SER confidence to forward audio to ASR."""

    ser_timeout_seconds: float = settings.PIPELINE_SER_TIMEOUT_SECONDS
    """Hard timeout for the SER inference call."""

    ser_window_seconds: float = settings.PIPELINE_SER_WINDOW_SECONDS
    """Audio (seconds, ending at the chunk's end) SER scores for each live chunk."""

    # ── ASR stage ─────────────────────────────────────────────────────────────
    asr_window_seconds: float = settings.PIPELINE_ASR_WINDOW_SECONDS
    """Rolling audio context window (seconds) collected before calling Whisper."""

    asr_timeout_seconds: float = settings.PIPELINE_ASR_TIMEOUT_SECONDS
    """Hard timeout for the ASR transcription call."""

    whisper_model_size: str = settings.WHISPER_MODEL_SIZE
    """Whisper model variant: tiny | base | small | medium | large."""

    # ── Toxicity stage ────────────────────────────────────────────────────────
    toxicity_threshold: float = settings.PIPELINE_TOXICITY_THRESHOLD
    """P(toxic) at/above which the binary classifier's output is labelled ``toxic``."""

    offensive_threshold: float = settings.PIPELINE_OFFENSIVE_THRESHOLD
    """P(toxic) at/above which (and below ``toxicity_threshold``) the label is ``offensive``."""

    toxicity_timeout_seconds: float = settings.PIPELINE_TOXICITY_TIMEOUT_SECONDS
    """Hard timeout for the toxicity classification call."""

    # ── Decision engine fusion weights ────────────────────────────────────────
    emotion_weight: float = settings.PIPELINE_EMOTION_WEIGHT
    """Contribution of emotion confidence to the fusion score (0–1)."""

    toxicity_weight: float = settings.PIPELINE_TOXICITY_WEIGHT
    """Contribution of toxicity confidence to the fusion score (0–1)."""

    # ── Decision engine fusion bands ──────────────────────────────────────────
    mute_fusion_threshold: float = settings.PIPELINE_FUSION_MUTE_THRESHOLD
    """Fusion score at/above which a toxic-tier label is muted."""

    mask_fusion_threshold: float = settings.PIPELINE_FUSION_MASK_THRESHOLD
    """Fusion score at/above which a non-safe label is masked (below: warn)."""

    toxic_mask_ignores_emotion: bool = settings.PIPELINE_TOXIC_MASK_IGNORES_EMOTION
    """Mask a ``toxic`` label (P(toxic) >= ``toxicity_threshold``) whatever the fusion score."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.offensive_threshold <= self.toxicity_threshold <= 1.0:
            raise ValueError("Require 0 <= offensive_threshold <= toxicity_threshold <= 1.")
        if not 0.0 <= self.mask_fusion_threshold <= self.mute_fusion_threshold <= 1.0:
            raise ValueError("Require 0 <= mask_fusion_threshold <= mute_fusion_threshold <= 1.")


# Module-level default — used by the pipeline when no override is provided.
default_pipeline_config = PipelineConfig()
