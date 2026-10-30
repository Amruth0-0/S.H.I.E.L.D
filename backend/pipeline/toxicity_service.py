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
- RealToxicityInference  : Async adapter around the shield_models DistilBERT
                           ONNX classifier.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Optional

from utils.logger import logger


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


# ── Real implementation ────────────────────────────────────────────────────────

class RealToxicityInference(ToxicityInference):
    """Async adapter around ``shield_models.inference.ToxicityInference``.

    The exported DistilBERT model is binary (P(toxic)).  Its score is mapped
    onto the pipeline's label set in three bands:

        P(toxic) >= toxic_threshold     → "toxic"      (confidence = P)
        P(toxic) >= offensive_threshold → "offensive"  (confidence = P)
        otherwise                       → "safe"       (confidence = 1 - P)

    Inference runs in ``executor`` so the event loop is never blocked.
    """

    def __init__(
        self,
        engine,
        executor: Optional[Executor] = None,
        toxic_threshold: float = 0.70,
        offensive_threshold: float = 0.50,
    ) -> None:  # noqa: D107
        if not offensive_threshold <= toxic_threshold:
            raise ValueError("offensive_threshold must be <= toxic_threshold.")
        self._engine = engine
        self._executor = executor
        self._toxic_threshold = toxic_threshold
        self._offensive_threshold = offensive_threshold
        logger.info(
            f"[RealToxicityInference] Initialised — model={engine.model_path.name}, "
            f"toxic>={toxic_threshold:.2f}, offensive>={offensive_threshold:.2f}"
        )

    async def classify(self, text: str) -> ToxicityResult:
        """Score ``text`` with the toxicity model in the inference executor."""
        if not text or not text.strip():
            return ToxicityResult(label="safe", confidence=1.0, latency_ms=0.0)

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(self._executor, self._engine.predict, text)
        p_toxic = float(result["toxicity_score"])

        if p_toxic >= self._toxic_threshold:
            label, confidence = "toxic", p_toxic
        elif p_toxic >= self._offensive_threshold:
            label, confidence = "offensive", p_toxic
        else:
            label, confidence = "safe", 1.0 - p_toxic

        return ToxicityResult(
            label=label,
            confidence=round(confidence, 4),
            latency_ms=result["latency_ms"],
            raw_scores={"toxic": round(p_toxic, 4), "safe": round(1.0 - p_toxic, 4)},
        )
