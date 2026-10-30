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
- RealSERInference   : Async adapter around shield_models SER v2
                       (single-file ONNX: raw audio → wav2vec2 layer 3 → MLP).
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from utils.logger import logger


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


def ser_analysis_audio(
    chunk_pcm: bytes,
    context_pcm: bytes,
    window_seconds: float,
    sample_rate: int,
    bytes_per_sample: int = 2,
) -> bytes:
    """Audio SER scores for one live chunk.

    ``context_pcm`` is recent audio ending at the chunk's end (the job's ASR
    window).  Returns its last ``window_seconds``, or the chunk itself when
    that is not longer (window <= chunk, or no context yet).
    """
    want = int(window_seconds * sample_rate) * bytes_per_sample
    if want <= len(chunk_pcm) or len(context_pcm) <= len(chunk_pcm):
        return chunk_pcm
    return context_pcm[-want:]


# Labels whose probability drives the SER trigger (shield_models TRIGGER_EMOTIONS;
# "fear" is the short form some mocks use; "aggressive" is the binary gate's, D24).
AGGRESSION_EMOTIONS = ("angry", "disgust", "fearful", "fear", "aggressive")


def aggression_result(ser_result: SERResult) -> SERResult:
    """``ser_result`` re-expressed by its strongest aggression emotion.

    An untriggered result reports its top-1 emotion (often a confident
    ``neutral``), which must not feed the fusion score as if it were anger.
    Used for untriggered utterances sent to the calm-speech ASR fallback (D16).
    """
    scores = {e: p for e, p in (ser_result.raw_scores or {}).items() if e.lower() in AGGRESSION_EMOTIONS}
    if scores:
        emotion = max(scores, key=scores.get)
        confidence = scores[emotion]
    elif ser_result.emotion.lower() in AGGRESSION_EMOTIONS:
        emotion, confidence = ser_result.emotion, ser_result.confidence
    else:
        emotion, confidence = "neutral", 0.0
    return replace(ser_result, emotion=emotion, confidence=float(confidence))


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


# ── Real implementation ────────────────────────────────────────────────────────

class RealSERInference(SERInference):
    """Async adapter around ``shield_models.inference.SERInference`` (SER v2).

    The wrapped engine is synchronous (single-file ONNX), so every call is
    dispatched to ``executor`` to keep the event loop free.

    Triggering is emotion-aware and decided by the engine: it fires when
    P(angry | disgust | fearful) reaches the engine's calibrated threshold.
    The generic ``trigger_threshold`` argument of :meth:`predict` is ignored.
    When triggered, the reported emotion/confidence is the aggression emotion
    that fired; otherwise it is the top-1 prediction.

    Args:
        engine:   A loaded ``shield_models`` SERInference instance.
        executor: Thread pool for blocking inference (None = loop default).
    """

    def __init__(self, engine, executor: Optional[Executor] = None) -> None:  # noqa: D107
        self._engine = engine
        self._executor = executor
        logger.info(
            f"[RealSERInference] Initialised — model={engine.model_path.name}, "
            f"trigger_threshold={engine.trigger_threshold:.2f}"
        )

    async def predict(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        trigger_threshold: float = 0.60,  # noqa: ARG002 — engine owns the trigger
    ) -> SERResult:
        """Run SER v2 on raw 16-bit PCM in the inference executor."""
        if not pcm_bytes:
            return SERResult(emotion="neutral", confidence=0.0, triggered=False, latency_ms=0.0)

        waveform = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(self._executor, self._engine.predict, waveform, sample_rate)

        triggered = result["trigger_flag"]
        return SERResult(
            emotion=result["trigger_emotion"] if triggered else result["emotion"],
            confidence=result["trigger_score"] if triggered else result["confidence"],
            triggered=triggered,
            latency_ms=result["latency_ms"],
            raw_scores=result["scores"],
        )
