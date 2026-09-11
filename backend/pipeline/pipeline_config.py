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

from app.config import settings


@dataclass
class PipelineConfig:
    """All tunable parameters for the moderation pipeline."""

    # ── SER stage ────────────────────────────────────────────────────────────
    ser_trigger_threshold: float = settings.PIPELINE_SER_TRIGGER_THRESHOLD
    """Minimum SER confidence to forward audio to ASR."""

    ser_timeout_seconds: float = settings.PIPELINE_SER_TIMEOUT_SECONDS
    """Hard timeout for the SER inference call."""

    # ── ASR stage ─────────────────────────────────────────────────────────────
    asr_window_seconds: float = settings.PIPELINE_ASR_WINDOW_SECONDS
    """Rolling audio context window (seconds) collected before calling Whisper."""

    asr_timeout_seconds: float = settings.PIPELINE_ASR_TIMEOUT_SECONDS
    """Hard timeout for the ASR transcription call."""

    whisper_model_size: str = settings.WHISPER_MODEL_SIZE
    """Whisper model variant: tiny | base | small | medium | large."""

    # ── Toxicity stage ────────────────────────────────────────────────────────
    toxicity_threshold: float = settings.PIPELINE_TOXICITY_THRESHOLD
    """Minimum toxicity confidence to trigger a non-allow action."""

    toxicity_timeout_seconds: float = settings.PIPELINE_TOXICITY_TIMEOUT_SECONDS
    """Hard timeout for the toxicity classification call."""

    # ── Decision engine fusion weights ────────────────────────────────────────
    emotion_weight: float = settings.PIPELINE_EMOTION_WEIGHT
    """Contribution of emotion confidence to the fusion score (0–1)."""

    toxicity_weight: float = settings.PIPELINE_TOXICITY_WEIGHT
    """Contribution of toxicity confidence to the fusion score (0–1)."""


# Module-level default — used by the pipeline when no override is provided.
default_pipeline_config = PipelineConfig()
