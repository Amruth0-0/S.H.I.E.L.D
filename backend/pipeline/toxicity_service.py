"""
toxicity_service.py
───────────────────
Toxicity Classification service interface and implementations.

Contract
────────
Every implementation must subclass ToxicityInference and implement classify().
Inputs are plain text strings (the Whisper transcript).  Outputs follow
ToxicityResult.

Implementations
───────────────
- MockToxicityInference  : Deterministic mock for testing.
- RealToxicityInference  : Placeholder stub — to be wired up after Issue #2
                           delivers the trained toxicity model.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from app.logger import logger


# ── Data contract ──────────────────────────────────────────────────────────────

# Canonical toxicity labels used across the pipeline.
TOXICITY_LABELS = ("safe", "offensive", "toxic", "hate_speech", "threat", "harassment")


@dataclass
class ToxicityResult:
    """Structured output from the toxicity classification stage."""

    label: str
    """Toxicity category: safe | offensive | toxic | hate_speech | threat | harassment."""

    confidence: float
    """Prediction confidence in [0.0, 1.0]."""

    latency_ms: float
    """Wall-clock classification time in milliseconds."""

    raw_scores: Optional[dict] = None
    """Optional per-label probability map for debugging."""


# ── Abstract base ──────────────────────────────────────────────────────────────

class ToxicityInference(ABC):
    """Abstract toxicity classification interface.

    Subclasses must be safe for concurrent async calls.  Models should be
    loaded once at construction time, not per classification request.
    """

    @abstractmethod
    async def classify(self, text: str) -> ToxicityResult:
        """Classify the toxicity of a text string.

        Args:
            text: Transcribed speech or any plain text input.

        Returns:
            ToxicityResult with label, confidence, and latency.
        """


# ── Mock implementation ────────────────────────────────────────────────────────

class MockToxicityInference(ToxicityInference):
    """Deterministic mock toxicity classifier for testing and parallel development.

    Args:
        forced_label:      The toxicity label to always return.
        forced_confidence: The confidence score to always return.
        simulated_latency_ms: Simulated async latency in milliseconds.

    Example — safe speech scenario:
        MockToxicityInference(forced_label="safe", forced_confidence=0.95)

    Example — hate speech scenario:
        MockToxicityInference(forced_label="hate_speech", forced_confidence=0.88)
    """

    def __init__(
        self,
        forced_label: str = "safe",
        forced_confidence: float = 0.95,
        simulated_latency_ms: float = 40.0,
    ) -> None:
        if forced_label not in TOXICITY_LABELS:
            raise ValueError(
                f"forced_label must be one of {TOXICITY_LABELS}, got '{forced_label}'"
            )
        self._label = forced_label
        self._confidence = max(0.0, min(1.0, forced_confidence))
        self._latency_ms = simulated_latency_ms
        logger.info(
            f"[MockToxicityInference] Initialised — "
            f"label={self._label}, confidence={self._confidence}"
        )

    async def classify(self, text: str) -> ToxicityResult:
        """Return deterministic mock classification."""
        if not text or not text.strip():
            logger.debug("[MockToxicityInference] Empty text received — returning safe.")
            return ToxicityResult(
                label="safe",
                confidence=1.0,
                latency_ms=0.0,
                raw_scores={lbl: (1.0 if lbl == "safe" else 0.0) for lbl in TOXICITY_LABELS},
            )

        start = time.perf_counter()
        await asyncio.sleep(self._latency_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        logger.debug(
            f"[MockToxicityInference] classify — "
            f"label={self._label}, confidence={self._confidence:.3f}, "
            f"latency={elapsed_ms:.1f}ms"
        )

        return ToxicityResult(
            label=self._label,
            confidence=self._confidence,
            latency_ms=round(elapsed_ms, 2),
            raw_scores={
                lbl: (self._confidence if lbl == self._label else 0.0)
                for lbl in TOXICITY_LABELS
            },
        )


# ── Real implementation stub ───────────────────────────────────────────────────

class RealToxicityInference(ToxicityInference):
    """Real toxicity inference wrapper — wired up after Issue #2 delivers the model.

    Drop-in replacement for MockToxicityInference.  The orchestrator code
    does not change; only the injected dependency changes.
    """

    def __init__(self, model_path: str) -> None:  # noqa: D107
        # TODO (Issue #2): Load trained toxicity classifier checkpoint here.
        raise NotImplementedError(
            "RealToxicityInference is not yet available. "
            "Use MockToxicityInference until Issue #2 is complete."
        )

    async def classify(self, text: str) -> ToxicityResult:  # pragma: no cover
        raise NotImplementedError
