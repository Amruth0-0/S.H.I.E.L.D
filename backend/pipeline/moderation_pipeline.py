"""
moderation_pipeline.py
──────────────────────
Core orchestrator for the S.H.I.E.L.D. moderation pipeline.

Processing flow
───────────────
                    pcm_bytes + session_id
                            │
                            ▼
              SERInference.predict()   ← timeout: SER_TIMEOUT_SECONDS
                            │
                ┌───────────┴───────────┐
           triggered=False          triggered=True
                │                       │
                ▼                       ▼
          allow (fast-path)   Collect rolling buffer window
                                        │
                                        ▼
                            ASRService.transcribe()  ← timeout: ASR_TIMEOUT_SECONDS
                                        │
                              ┌─────────┴──────────┐
                         fallback=True        success=True
                              │                    │
                              ▼                    ▼
                        flag_for_review    hallucination guard ── degenerate/empty
                                                   │                  │
                                                   ▼                  ▼
                                    ToxicityInference.classify()  no toxicity call
                                                   │
                                                   ▼
                                          DecisionEngine.decide()
                                                   │
                                                   ▼
                                          AuditLogger.log()
                                                   │
                                                   ▼
                                          ModerationDecision

Thread safety
─────────────
The pipeline is stateless per call.  Shared service instances (SERInference,
ASRService, ToxicityInference) are injected at construction time.  Mocks are
inherently stateless.  Real services guard model access internally.

Rolling buffer
──────────────
When SER triggers, the caller passes up to ``config.asr_window_seconds`` of
recent audio (``rolling_pcm_window``) from the session's ``RollingAudioBuffer``.
This ensures Whisper receives enough context for a coherent transcript
(rather than just the 500ms triggering chunk).  The live WebSocket path
passes the whole utterance around the trigger instead (see
``services/inference_worker.py``).  Whisper output then passes the hallucination
guard (``pipeline/asr_guard.py``); rejected output is treated as an empty
transcript and skips the toxicity stage.

Callers that need to act on the SER result before deciding whether to run
ASR (e.g. the WebSocket worker's utterance segmenter) call :meth:`analyze_emotion`
first and pass the result to :meth:`process` via ``ser_result``.  The
calm-speech ASR fallback (D16) passes ``transcribe_untriggered=True`` to send an
untriggered utterance through ASR, the guard and toxicity anyway.

Usage
─────
    pipeline = ModerationPipeline(
        ser=MockSERInference(forced_emotion="angry", forced_confidence=0.91),
        asr=MockASRService(forced_transcript="You're dead meat."),
        toxicity=MockToxicityInference(forced_label="threat", forced_confidence=0.88),
    )

    decision = await pipeline.process(
        pcm_bytes=chunk["pcm_data"],
        session_id="session_abc",
        sample_rate=16000,
        rolling_pcm_window=window_bytes,  # Optional rolling ASR context
    )
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import Awaitable, Callable, Optional

from utils.logger import describe_transcript, logger
from config.settings import settings
from config.pipeline_config import PipelineConfig, default_pipeline_config
from pipeline.ser_service import SERInference, SERResult
from pipeline.asr_service import ASRService, ASRResult
from pipeline.asr_guard import check_transcript
from pipeline.toxicity_service import ToxicityInference, ToxicityResult
from pipeline.decision_engine import DecisionEngine, ModerationDecision, decision_engine

# Awaited with a stage name ("transcription", "toxicity_analysis") as the
# pipeline enters it; drives the frontend's processing_status indicator.
StageCallback = Callable[[str], Awaitable[None]]


class ModerationPipeline:
    """Orchestrates SER → ASR → Toxicity → Decision Engine.

    All service dependencies are injected explicitly, making the pipeline
    fully testable without real ML models.  Production wiring lives in
    ``pipeline/factory.py``.

    Args:
        ser:      Speech Emotion Recognition implementation.
        asr:      Automatic Speech Recognition implementation.
        toxicity: Toxicity classification implementation.
        engine:   Decision engine instance (defaults to the module singleton).
        config:   Pipeline configuration (defaults to global settings).
    """

    def __init__(
        self,
        ser: SERInference,
        asr: ASRService,
        toxicity: ToxicityInference,
        engine: Optional[DecisionEngine] = None,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self._ser = ser
        self._asr = asr
        self._toxicity = toxicity
        self._engine = engine or decision_engine
        self._config = config or default_pipeline_config
        self._asr_in_flight = 0
        logger.info(
            f"[ModerationPipeline] Initialised — "
            f"ser={type(self._ser).__name__}, "
            f"asr={type(self._asr).__name__}, "
            f"toxicity={type(self._toxicity).__name__}"
        )

    @property
    def config(self) -> PipelineConfig:
        return self._config

    @property
    def asr_busy(self) -> bool:
        """True while any ASR call through this pipeline is running (all sessions)."""
        return self._asr_in_flight > 0

    # ── Public API ─────────────────────────────────────────────────────────────

    async def analyze_emotion(self, pcm_bytes: bytes, sample_rate: int = 16000) -> SERResult:
        """Run only the SER stage (with timeout handling)."""
        return await self._run_ser(pcm_bytes, sample_rate)

    async def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000) -> ASRResult:
        """Run only the ASR stage (with timeout handling); used by offline evaluation."""
        return await self._run_asr(pcm_bytes, sample_rate)

    async def process(
        self,
        pcm_bytes: bytes,
        session_id: str,
        sample_rate: int = 16000,
        rolling_pcm_window: Optional[bytes] = None,
        start_chunk_idx: int = 0,
        end_chunk_idx: int = 0,
        ser_result: Optional[SERResult] = None,
        on_stage: Optional[StageCallback] = None,
        transcribe_untriggered: bool = False,
    ) -> ModerationDecision:
        """Run the full moderation pipeline on a PCM audio segment.

        Args:
            pcm_bytes:         The triggering 500ms audio chunk.
            session_id:        Active session identifier.
            sample_rate:       Audio sample rate in Hz.
            rolling_pcm_window: Pre-concatenated rolling context window bytes
                               (last N seconds, ending with ``pcm_bytes``).
                               If None, ``pcm_bytes`` is used as-is for ASR.
            start_chunk_idx:   First shell seq of ``pcm_bytes`` (inclusive).
            end_chunk_idx:     Last shell seq of ``pcm_bytes`` (inclusive).
            ser_result:        SER output already computed for ``pcm_bytes``
                               via :meth:`analyze_emotion`; skips stage 1.
            on_stage:          Optional callback awaited before ASR and
                               toxicity (see :data:`StageCallback`).
            transcribe_untriggered: Run ASR even when SER did not trigger
                               (calm-speech fallback, D16).

        Returns:
            ModerationDecision with action, reason, and full audit trail.

        Raises:
            ValueError: When ``pcm_bytes`` is empty.
        """
        if not pcm_bytes:
            raise ValueError("pcm_bytes must not be empty.")

        # Index contract: [start_chunk_idx, end_chunk_idx] is the inclusive
        # range of absolute shell seqs (250 ms slots) of the triggering
        # chunk.  They are carried through unchanged; when ASR runs on the
        # rolling window, the range is extended back over that window.
        start_chunk_idx, end_chunk_idx = sorted((start_chunk_idx, end_chunk_idx))
        start_chunk_idx = max(0, start_chunk_idx)
        end_chunk_idx = max(start_chunk_idx, end_chunk_idx)

        pipeline_start = time.perf_counter()

        # ── Stage 1: SER ───────────────────────────────────────────────────────
        if ser_result is None:
            ser_result = await self._run_ser(pcm_bytes, sample_rate)
        else:
            # Count the precomputed SER stage towards end-to-end latency.
            pipeline_start -= ser_result.latency_ms / 1000.0

        # ── Fast path: SER did not trigger ────────────────────────────────────
        if not ser_result.triggered and not transcribe_untriggered:
            total_ms = (time.perf_counter() - pipeline_start) * 1000.0
            logger.debug(
                f"[ModerationPipeline] session={session_id} — "
                f"SER not triggered (confidence={ser_result.confidence:.3f}). "
                f"Fast-path allow in {total_ms:.1f}ms."
            )
            return self._engine.decide(
                session_id=session_id,
                ser_result=ser_result,
                asr_result=None,
                toxicity_result=None,
                config=self._config,
                total_latency_ms=total_ms,
                start_chunk_idx=start_chunk_idx,
                end_chunk_idx=end_chunk_idx,
            )

        # ── Stage 2: ASR ───────────────────────────────────────────────────────
        # Use the rolling window for richer transcript context when available.
        asr_audio = rolling_pcm_window if rolling_pcm_window else pcm_bytes
        if on_stage is not None:
            await on_stage("transcription")
        asr_result = await self._run_asr(asr_audio, sample_rate)
        start_chunk_idx, end_chunk_idx = asr_window_range(
            start_chunk_idx, end_chunk_idx, window_bytes=len(asr_audio)
        )

        # ── ASR fallback path ──────────────────────────────────────────────────
        if asr_result.fallback:
            total_ms = (time.perf_counter() - pipeline_start) * 1000.0
            logger.warning(
                f"[ModerationPipeline] session={session_id} — "
                f"ASR failed. Defaulting to flag_for_review."
            )
            return self._engine.decide(
                session_id=session_id,
                ser_result=ser_result,
                asr_result=asr_result,
                toxicity_result=None,
                config=self._config,
                total_latency_ms=total_ms,
                start_chunk_idx=start_chunk_idx,
                end_chunk_idx=end_chunk_idx,
            )

        # ── Hallucination guard: degenerate Whisper output → empty transcript ──
        rejected = check_transcript(asr_result)
        if rejected is not None:
            logger.warning(
                f"[ModerationPipeline] session={session_id} — "
                f"ASR output rejected ({rejected}): '{asr_result.transcript[:80]}'. "
                f"Treating as an empty transcript."
            )
            asr_result = replace(asr_result, transcript="", rejected_reason=rejected)
        if not asr_result.transcript.strip():
            total_ms = (time.perf_counter() - pipeline_start) * 1000.0
            return self._engine.decide(
                session_id=session_id,
                ser_result=ser_result,
                asr_result=asr_result,
                toxicity_result=None,
                config=self._config,
                total_latency_ms=total_ms,
                start_chunk_idx=start_chunk_idx,
                end_chunk_idx=end_chunk_idx,
            )

        # ── Stage 3: Toxicity ──────────────────────────────────────────────────
        if on_stage is not None:
            await on_stage("toxicity_analysis")
        toxicity_result = await self._run_toxicity(asr_result.transcript)

        # ── Stage 4: Decision engine ───────────────────────────────────────────
        total_ms = (time.perf_counter() - pipeline_start) * 1000.0
        logger.info(
            f"[ModerationPipeline] session={session_id} — "
            f"Pipeline complete in {total_ms:.1f}ms | "
            f"SER={ser_result.emotion}({ser_result.confidence:.2f}) | "
            f"ASR=({describe_transcript(asr_result.transcript)}) | "
            f"Toxicity={toxicity_result.label}({toxicity_result.confidence:.2f})"
        )
        if settings.LOG_TRANSCRIPTS:
            logger.debug(f"[ModerationPipeline] session={session_id} — transcript={asr_result.transcript!r}")

        return self._engine.decide(
            session_id=session_id,
            ser_result=ser_result,
            asr_result=asr_result,
            toxicity_result=toxicity_result,
            config=self._config,
            total_latency_ms=total_ms,
            start_chunk_idx=start_chunk_idx,
            end_chunk_idx=end_chunk_idx,
        )

    async def process_text(self, text: str, session_id: str) -> ModerationDecision:
        """Moderate typed text: toxicity classification + text-only decision rules."""
        start = time.perf_counter()
        toxicity_result = await self._run_toxicity(text)
        return self._engine.decide_text(
            session_id=session_id,
            transcript=text,
            toxicity_result=toxicity_result,
            config=self._config,
            total_latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    # ── Private stage runners with timeout handling ────────────────────────────

    async def _run_ser(self, pcm_bytes: bytes, sample_rate: int) -> SERResult:
        """Run SER with a hard timeout; returns neutral on timeout."""
        try:
            return await asyncio.wait_for(
                self._ser.predict(
                    pcm_bytes,
                    sample_rate,
                    trigger_threshold=self._config.ser_trigger_threshold,
                ),
                timeout=self._config.ser_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.error(
                f"[ModerationPipeline] SER timed out after "
                f"{self._config.ser_timeout_seconds}s — returning neutral."
            )
            from pipeline.ser_service import SERResult as _SERResult  # noqa: PLC0415
            return _SERResult(
                emotion="neutral",
                confidence=0.0,
                triggered=False,
                latency_ms=self._config.ser_timeout_seconds * 1000,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[ModerationPipeline] SER error: {exc}")
            from pipeline.ser_service import SERResult as _SERResult  # noqa: PLC0415
            return _SERResult(
                emotion="neutral",
                confidence=0.0,
                triggered=False,
                latency_ms=0.0,
            )

    async def _run_asr(self, pcm_bytes: bytes, sample_rate: int) -> ASRResult:
        """Run ASR with a hard timeout; returns fallback on timeout."""
        self._asr_in_flight += 1
        try:
            return await asyncio.wait_for(
                self._asr.transcribe(pcm_bytes, sample_rate),
                timeout=self._config.asr_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.error(
                f"[ModerationPipeline] ASR timed out after "
                f"{self._config.asr_timeout_seconds}s — returning fallback."
            )
            from pipeline.asr_service import ASRResult as _ASRResult  # noqa: PLC0415
            return _ASRResult(
                transcript="",
                success=False,
                fallback=True,
                latency_ms=self._config.asr_timeout_seconds * 1000,
                error="ASR timed out.",
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[ModerationPipeline] ASR error: {exc}")
            from pipeline.asr_service import ASRResult as _ASRResult  # noqa: PLC0415
            return _ASRResult(
                transcript="",
                success=False,
                fallback=True,
                latency_ms=0.0,
                error=str(exc),
            )
        finally:
            self._asr_in_flight -= 1

    async def _run_toxicity(self, text: str) -> ToxicityResult:
        """Run toxicity classification with a hard timeout."""
        try:
            return await asyncio.wait_for(
                self._toxicity.classify(text),
                timeout=self._config.toxicity_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.error(
                f"[ModerationPipeline] Toxicity timed out after "
                f"{self._config.toxicity_timeout_seconds}s — returning safe fallback."
            )
            from pipeline.toxicity_service import ToxicityResult as _ToxResult  # noqa: PLC0415
            return _ToxResult(
                label="safe",
                confidence=0.0,
                latency_ms=self._config.toxicity_timeout_seconds * 1000,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[ModerationPipeline] Toxicity error: {exc}")
            from pipeline.toxicity_service import ToxicityResult as _ToxResult  # noqa: PLC0415
            return _ToxResult(label="safe", confidence=0.0, latency_ms=0.0)


def asr_window_range(start_chunk_idx: int, end_chunk_idx: int, window_bytes: int) -> tuple[int, int]:
    """Extend an inclusive slot range back over an ASR window ending at ``end_chunk_idx``.

    The window covers ``ceil(window_bytes / slot_bytes)`` 250 ms slots; the
    range never shrinks below the triggering chunk and never goes below 0.
    """
    slot_bytes = settings.SAMPLE_RATE * settings.bytes_per_sample * 250 // 1000
    window_slots = max(1, -(-window_bytes // slot_bytes))
    return max(0, min(start_chunk_idx, end_chunk_idx - window_slots + 1)), end_chunk_idx

