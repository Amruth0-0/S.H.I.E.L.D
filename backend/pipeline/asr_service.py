"""
asr_service.py
──────────────
Automatic Speech Recognition (ASR) service interface and implementations.

Contract
────────
Every implementation must subclass ASRService and implement transcribe().
On timeout or internal error the service must return ASRResult with
``success=False, fallback=True`` — the pipeline will then default to
"flag_for_review" rather than crashing or silently allowing.

Implementations
───────────────
- MockASRService     : Deterministic mock for testing.  No ML libraries needed.
- WhisperASRService  : Real OpenAI Whisper integration, lazy-loaded on first call.
- FasterWhisperASRService : Whisper on CTranslate2 (faster-whisper, int8 on CPU),
                       selected with ``ASR_ENGINE=faster``.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import numpy as np

from utils.logger import logger


# ── Data contract ──────────────────────────────────────────────────────────────

@dataclass
class ASRResult:
    """Structured output from the ASR transcription stage."""

    transcript: str
    """The transcribed text.  Empty string on failure."""

    language: str = "en"
    """Detected or assumed language code."""

    latency_ms: float = 0.0
    """Wall-clock transcription time in milliseconds."""

    success: bool = True
    """False when the service encountered an error or timed out."""

    fallback: bool = False
    """True when the result is a safe-fallback (not a real transcription)."""

    error: Optional[str] = None
    """Human-readable error description (only set when success=False)."""

    avg_logprob: Optional[float] = None
    """Token-weighted mean log-probability of the decode (Whisper only)."""

    no_speech_prob: Optional[float] = None
    """Highest Whisper no-speech probability over the segments (Whisper only)."""

    rejected_reason: Optional[str] = None
    """Set when the hallucination guard discarded the transcript (see asr_guard)."""


def decode_confidence(segments: list) -> tuple[Optional[float], Optional[float]]:
    """Summarise Whisper segments as (token-weighted avg_logprob, max no_speech_prob).

    Returns ``(None, None)`` when Whisper produced no segments.
    """
    if not segments:
        return None, None
    weights = [max(1, len(seg.get("tokens") or ())) for seg in segments]
    avg_logprob = sum(w * float(seg["avg_logprob"]) for w, seg in zip(weights, segments)) / sum(weights)
    no_speech_prob = max(float(seg["no_speech_prob"]) for seg in segments)
    return round(avg_logprob, 4), round(no_speech_prob, 4)


# ── Abstract base ──────────────────────────────────────────────────────────────

class ASRService(ABC):
    """Abstract ASR / Speech-to-Text interface.

    Implementations must be safe for concurrent async calls.  Models must be
    loaded once (or lazily on first call) — never per transcription request.
    """

    @abstractmethod
    async def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
    ) -> ASRResult:
        """Transcribe a PCM audio segment to text.

        Args:
            pcm_bytes: Raw 16-bit little-endian mono PCM audio bytes.
            sample_rate: Audio sample rate in Hz.

        Returns:
            ASRResult.  On failure, returns a safe fallback result
            (success=False, fallback=True) rather than raising.
        """


# ── Mock implementation ────────────────────────────────────────────────────────

class MockASRService(ASRService):
    """Deterministic mock ASR for testing and parallel development.

    Args:
        forced_transcript: Text returned by transcribe().
        should_fail: When True the mock simulates an ASR timeout/failure and
                     returns a fallback result (success=False, fallback=True).
        simulated_latency_ms: Simulated async latency.
    """

    def __init__(
        self,
        forced_transcript: str = "This is a mock transcription.",
        should_fail: bool = False,
        simulated_latency_ms: float = 80.0,
    ) -> None:
        self._transcript = forced_transcript
        self._should_fail = should_fail
        self._latency_ms = simulated_latency_ms
        logger.info(
            f"[MockASRService] Initialised — "
            f"should_fail={self._should_fail}, transcript='{self._transcript[:40]}...'"
            if len(self._transcript) > 40
            else f"[MockASRService] Initialised — should_fail={self._should_fail}"
        )

    async def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
    ) -> ASRResult:
        """Return deterministic mock transcription."""
        if not pcm_bytes:
            logger.warning("[MockASRService] Received empty PCM bytes — returning empty transcript.")
            return ASRResult(
                transcript="",
                success=True,
                fallback=False,
                latency_ms=0.0,
            )

        start = time.perf_counter()
        await asyncio.sleep(self._latency_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if self._should_fail:
            logger.warning("[MockASRService] Simulated ASR failure — returning fallback result.")
            return ASRResult(
                transcript="",
                success=False,
                fallback=True,
                latency_ms=round(elapsed_ms, 2),
                error="Simulated ASR failure in MockASRService.",
            )

        logger.debug(
            f"[MockASRService] transcribe — "
            f"transcript='{self._transcript[:60]}', latency={elapsed_ms:.1f}ms"
        )
        return ASRResult(
            transcript=self._transcript,
            language="en",
            latency_ms=round(elapsed_ms, 2),
            success=True,
            fallback=False,
        )


# ── Real Whisper implementation ────────────────────────────────────────────────

class WhisperASRService(ASRService):
    """Real Whisper ASR integration with lazy model loading.

    The Whisper model is loaded on the first transcribe() call and then
    reused for subsequent calls.  A threading.Lock guards model initialisation
    so concurrent first-calls do not load the model twice.

    Target latency: < 500 ms using whisper-tiny on CPU.

    Decoding is bounded (see :attr:`DECODE_OPTIONS`): Whisper's defaults
    detect the language and, when a decode fails its quality checks, retry at
    up to six temperatures — on CPU that pushed some calls to the 5 s ASR
    timeout (measured with ``evaluation/decision_latency.py``: p95 4.8 s vs
    331 ms bounded). The pipeline is English-only.
    """

    #: Single greedy decode in English, no conditioning on earlier text.
    DECODE_OPTIONS = {"language": "en", "temperature": 0.0, "condition_on_previous_text": False}

    def __init__(self, model_size: str = "tiny", executor: Optional[Executor] = None) -> None:
        self._model_size = model_size
        self._executor = executor
        self._model = None  # Lazy-loaded on first call, or eagerly via load()
        self._lock = asyncio.Lock()
        logger.info(f"[WhisperASRService] Configured with model_size='{model_size}' (lazy load).")

    @property
    def model_size(self) -> str:
        return self._model_size

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the Whisper model synchronously (startup / readiness checks).

        Raises:
            ImportError: openai-whisper is not installed.
            Exception: the model weights could not be loaded.
        """
        if self._model is not None:
            return
        import whisper  # type: ignore[import]  # noqa: PLC0415
        logger.info(f"[WhisperASRService] Loading whisper '{self._model_size}' model…")
        self._model = whisper.load_model(self._model_size, device="cpu")
        logger.info("[WhisperASRService] Whisper model loaded successfully.")

    def _decode(self, audio: "np.ndarray") -> dict:
        """Blocking decode of 16 kHz float32 audio (runs in the executor).

        Returns Whisper's result dict: ``text``, ``language`` and ``segments``
        (each with ``avg_logprob``, ``no_speech_prob`` and ``tokens``).
        """
        return self._model.transcribe(audio, fp16=False, **self.DECODE_OPTIONS)

    async def _ensure_model_loaded(self) -> None:
        """Load the Whisper model once, without blocking the event loop."""
        if self._model is not None:
            return
        async with self._lock:
            if self._model is not None:  # Double-checked locking
                return
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, self.load)

    async def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
    ) -> ASRResult:
        """Transcribe PCM audio using OpenAI Whisper."""
        if not pcm_bytes:
            return ASRResult(transcript="", success=True, fallback=False, latency_ms=0.0)

        start = time.perf_counter()
        try:
            await self._ensure_model_loaded()

            import numpy as np  # noqa: PLC0415

            # Convert raw PCM bytes to float32 numpy array normalised to [-1, 1]
            audio_np = (
                np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            )

            # Whisper expects 16 kHz audio; resample if necessary
            if sample_rate != 16000:
                import librosa  # type: ignore[import]  # noqa: PLC0415
                audio_np = librosa.resample(audio_np, orig_sr=sample_rate, target_sr=16000)

            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(self._executor, self._decode, audio_np)

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            transcript = result.get("text", "").strip()
            language = result.get("language", "en")
            avg_logprob, no_speech_prob = decode_confidence(result.get("segments") or [])

            logger.debug(
                f"[{type(self).__name__}] transcribe — "
                f"language={language}, "
                f"transcript='{transcript[:60]}', "
                f"avg_logprob={avg_logprob}, no_speech_prob={no_speech_prob}, "
                f"latency={elapsed_ms:.1f}ms"
            )
            return ASRResult(
                transcript=transcript,
                language=language,
                latency_ms=round(elapsed_ms, 2),
                success=True,
                fallback=False,
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
            )

        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.error(f"[{type(self).__name__}] Transcription timed out after {elapsed_ms:.0f}ms.")
            return ASRResult(
                transcript="",
                success=False,
                fallback=True,
                latency_ms=round(elapsed_ms, 2),
                error="ASR timed out.",
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.error(f"[{type(self).__name__}] Transcription error: {exc}")
            return ASRResult(
                transcript="",
                success=False,
                fallback=True,
                latency_ms=round(elapsed_ms, 2),
                error=str(exc),
            )


# ── faster-whisper (CTranslate2) implementation ───────────────────────────────

class FasterWhisperASRService(WhisperASRService):
    """Whisper on CTranslate2 via ``faster-whisper`` — int8 weights on CPU.

    Same contract and bounded decoding as :class:`WhisperASRService` (D7),
    plus ``beam_size=1`` (a single greedy hypothesis). Segment
    ``avg_logprob`` / ``no_speech_prob`` are passed through, so the
    hallucination guard (``pipeline/asr_guard.py``) works unchanged.

    Args:
        model: A faster-whisper model name (``tiny.en``, ``base.en`` …, downloaded
            from the Hugging Face Hub on first use) or a local CTranslate2 model
            directory (``shield_models.model_cache.resolve_faster_whisper``).
        executor: Executor for the blocking model calls.
        cpu_threads: CTranslate2 intra-op threads per call; 0 = library default.
        compute_type: CTranslate2 quantisation (``int8`` on CPU).
    """

    #: Single greedy decode in English, no conditioning on earlier text.
    DECODE_OPTIONS = {
        "language": "en",
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "beam_size": 1,
    }

    def __init__(
        self,
        model: str = "base.en",
        executor: Optional[Executor] = None,
        cpu_threads: int = 0,
        compute_type: str = "int8",
    ) -> None:
        super().__init__(model_size=model, executor=executor)
        self._cpu_threads = cpu_threads
        self._compute_type = compute_type

    def load(self) -> None:
        """Load the CTranslate2 model synchronously (startup / readiness checks).

        Raises:
            ImportError: faster-whisper is not installed.
            Exception: the model could not be loaded.
        """
        if self._model is not None:
            return
        from faster_whisper import WhisperModel  # type: ignore[import]  # noqa: PLC0415
        logger.info(
            f"[FasterWhisperASRService] Loading faster-whisper '{self._model_size}' "
            f"({self._compute_type}, cpu_threads={self._cpu_threads})…"
        )
        self._model = WhisperModel(
            self._model_size,
            device="cpu",
            compute_type=self._compute_type,
            cpu_threads=self._cpu_threads,
        )
        logger.info("[FasterWhisperASRService] Model loaded successfully.")

    def _decode(self, audio: "np.ndarray") -> dict:
        segments, info = self._model.transcribe(audio, **self.DECODE_OPTIONS)
        # ``segments`` is a lazy generator: decoding happens while it is consumed.
        segments = [
            {
                "avg_logprob": seg.avg_logprob,
                "no_speech_prob": seg.no_speech_prob,
                "tokens": seg.tokens,
                "text": seg.text,
            }
            for seg in segments
        ]
        return {
            "text": "".join(seg["text"] for seg in segments),
            "language": getattr(info, "language", None) or "en",
            "segments": segments,
        }
