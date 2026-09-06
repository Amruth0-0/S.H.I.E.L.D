"""
ser_service.py
──────────────
Speech Emotion Recognition (SER) service interface and implementations.

Contract
────────
Every implementation must subclass SERInference and implement predict().
The orchestrator treats these classes as black boxes — it only reads SERResult.

Implementations
───────────────
- MockSERInference   : Deterministic mock for testing and parallel development.
                       No ML libraries needed.
- RealSERInference   : Placeholder stub — to be wired up once Issue #2 delivers
                       the trained SER model checkpoint.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from app.logger import logger


# ── Data contract ──────────────────────────────────────────────────────────────

@dataclass
class SERResult:
    """Structured output from the SER inference stage."""

    emotion: str
    """Predicted emotion label (e.g. 'angry', 'neutral', 'happy', 'sad', 'fear')."""

    confidence: float
    """Prediction confidence in [0.0, 1.0]."""

    triggered: bool
    """True when confidence >= configured SER trigger threshold."""

    latency_ms: float
    """Wall-clock inference time in milliseconds."""

    raw_scores: Optional[dict] = None
    """Optional per-class probability map for debugging (e.g. {'angry': 0.91, ...})."""


# ── Abstract base ──────────────────────────────────────────────────────────────

class SERInference(ABC):
    """Abstract Speech Emotion Recognition interface.

    Subclasses must be safe for concurrent async calls.  Models should be
    loaded once at construction time, not per call.
    """

    @abstractmethod
    async def predict(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        trigger_threshold: float = 0.60,
    ) -> SERResult:
        """Run SER inference on a PCM audio segment.

        Args:
            pcm_bytes: Raw 16-bit little-endian mono PCM audio bytes.
            sample_rate: Audio sample rate in Hz (typically 16 000).
            trigger_threshold: Confidence level above which ``triggered`` is True.

        Returns:
            SERResult containing emotion prediction, confidence, and latency.
        """


# ── Mock implementation ────────────────────────────────────────────────────────

class MockSERInference(SERInference):
    """Deterministic mock SER service for testing and parallel development.

    Behaviour is controlled by ``forced_emotion`` and ``forced_confidence``
    constructor arguments.  When left as ``None`` the mock returns 'neutral'
    with confidence 0.30 (below any reasonable trigger threshold), allowing
    the pipeline to exercise the "allow" path by default.

    To exercise the triggered path inject:
        MockSERInference(forced_emotion="angry", forced_confidence=0.92)
    """

    VALID_EMOTIONS = ("angry", "neutral", "happy", "sad", "fear", "disgust", "surprise")

    def __init__(
        self,
        forced_emotion: str = "neutral",
        forced_confidence: float = 0.30,
        simulated_latency_ms: float = 15.0,
    ) -> None:
        if forced_emotion not in self.VALID_EMOTIONS:
            raise ValueError(
                f"forced_emotion must be one of {self.VALID_EMOTIONS}, "
                f"got '{forced_emotion}'"
            )
        self._emotion = forced_emotion
        self._confidence = max(0.0, min(1.0, forced_confidence))
        self._latency_ms = simulated_latency_ms
        logger.info(
            f"[MockSERInference] Initialised — "
            f"emotion={self._emotion}, confidence={self._confidence}"
        )

    async def predict(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        trigger_threshold: float = 0.60,
    ) -> SERResult:
        """Return deterministic mock prediction."""
        if not pcm_bytes:
            logger.warning("[MockSERInference] Received empty PCM bytes — returning neutral.")
            return SERResult(
                emotion="neutral",
                confidence=0.0,
                triggered=False,
                latency_ms=0.0,
            )

        start = time.perf_counter()
        # Simulate async I/O latency without blocking the event loop
        await asyncio.sleep(self._latency_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        triggered = self._confidence >= trigger_threshold

        logger.debug(
            f"[MockSERInference] predict — "
            f"emotion={self._emotion}, confidence={self._confidence:.3f}, "
            f"triggered={triggered}, latency={elapsed_ms:.1f}ms"
        )

        return SERResult(
            emotion=self._emotion,
            confidence=self._confidence,
            triggered=triggered,
            latency_ms=round(elapsed_ms, 2),
            raw_scores={e: (self._confidence if e == self._emotion else 0.0)
                        for e in self.VALID_EMOTIONS},
        )


# ── Real implementation stub ───────────────────────────────────────────────────

class RealSERInference(SERInference):
    """Real SER inference wrapper — wired up after Issue #2 delivers trained models.

    Drop-in replacement for MockSERInference.  The orchestrator code does not
    need to change; only the dependency injected into ModerationPipeline changes.
    """

    def __init__(self, model_path: str) -> None:  # noqa: D107
        # TODO (Issue #2): Load trained SER model checkpoint here.
        raise NotImplementedError(
            "RealSERInference is not yet available. "
            "Use MockSERInference until Issue #2 is complete."
        )

    async def predict(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        trigger_threshold: float = 0.60,
    ) -> SERResult:  # pragma: no cover
        raise NotImplementedError
