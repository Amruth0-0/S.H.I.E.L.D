"""
app/inference_worker.py
───────────────────────
Per-session inference scheduling for the live WebSocket path.

The WebSocket receive loop must never wait on model inference, otherwise
audio frames back up in the socket while Whisper runs.  Instead, each speech
chunk becomes an :class:`InferenceJob` on a bounded per-session queue that a
single worker task drains:

    receive loop ──submit()──► asyncio.Queue(maxsize) ──► worker task
                     │                                     │
          full → drop oldest job               older than stale_after → drop
                                                           │
                                               SER ─► (ASR debounce) ─► pipeline
                                                           │
                                       persist ◄── decision ──► moderation_event
                                                           └──► chunk_decision (shell intercept)

Each stage change is also reported as a ``processing_status`` message
(emotion_detection → transcription → toxicity_analysis → decision → idle),
deduplicated so consecutive fast-path chunks do not repeat the same stage.

ASR debounce
────────────
Consecutive 500 ms chunks overlap by 250 ms, and each SER trigger would
otherwise send a 4 s window to Whisper, re-transcribing ~3.75 s of the same
audio four times a second.  :class:`AsrDebouncer` trims every ASR window to
start where the previous one ended and skips ASR until at least
``min_new_bytes`` of untranscribed audio exist.

Shutdown
────────
:meth:`SessionInferenceWorker.stop` discards pending jobs but lets an in-flight
decision write finish: the persist call runs in its own shielded task, so
cancelling the worker can never interrupt a DB transaction half-way (which
would leave the SQLite write lock held and the pooled connection unusable).
``stop()`` itself ignores cancellation of its caller and is bounded by
``stop_timeout_s``, so a client disconnect never leaves the endpoint hanging.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import anyio

from app.logger import logger
from app.moderation_events import moderation_event_payload, processing_status_message
from pipeline.decision_engine import ModerationDecision
from pipeline.latency_logger import latency_logger
from pipeline.moderation_pipeline import ModerationPipeline, StageCallback
from pipeline.ser_service import SERResult


@dataclass
class InferenceJob:
    """One speech chunk plus the ASR context window captured at enqueue time."""

    chunk_id: str
    chunk_index: int
    pcm: bytes
    start_ms: float
    end_ms: float
    end_byte: int
    """Absolute byte offset (since session start) of the chunk's end."""
    window: bytes
    """Up to PIPELINE_ASR_WINDOW_SECONDS of audio ending at ``end_byte``."""
    window_start_byte: int
    enqueued_at: float
    start_chunk_idx: int = 0
    """First absolute shell seq covered by ``pcm`` (inclusive)."""
    end_chunk_idx: int = 0
    """Last absolute shell seq covered by ``pcm`` (inclusive)."""


class AsrDebouncer:
    """Keeps consecutive ASR windows from overlapping."""

    def __init__(self, min_new_bytes: int) -> None:
        self._min_new_bytes = min_new_bytes
        self._last_end_byte = 0

    def select(self, job: InferenceJob) -> Optional[bytes]:
        """Return the not-yet-transcribed part of ``job.window``, or None to skip ASR."""
        start = max(job.window_start_byte, self._last_end_byte)
        if job.end_byte - start < self._min_new_bytes:
            return None
        return job.window[start - job.window_start_byte:]

    def commit(self, end_byte: int) -> None:
        self._last_end_byte = max(self._last_end_byte, end_byte)


def build_moderation_event(
    decision: ModerationDecision, job: InferenceJob, event_id: Optional[str] = None
) -> dict:
    """Serialise a decision as the ``moderation_event`` message (PIPELINE_MAP.md §4).

    ``event_id`` is the persisted Decision row id when available, so live
    events and ``GET /sessions/{id}/events`` share ids.
    """
    return {
        "type": "moderation_event",
        "payload": moderation_event_payload(
            decision,
            event_id=event_id or str(uuid.uuid4()),
            chunk_id=job.chunk_id,
            start_sec=job.start_ms / 1000.0,
            end_sec=job.end_ms / 1000.0,
        ),
    }


def build_chunk_decision(decision: ModerationDecision, job: InferenceJob) -> dict:
    """Serialise a decision for the native shell's delay-buffer intercept.

    Uses backend action names (``mute`` / ``mask`` / ...) and the decision's
    inclusive absolute shell-seq range, which the webview forwards unchanged to
    the ``register_moderation_decision`` IPC command.
    """
    return {
        "type": "chunk_decision",
        "chunk_id": job.chunk_id,
        "session_id": decision.session_id,
        "start_chunk_idx": decision.start_chunk_idx,
        "end_chunk_idx": decision.end_chunk_idx,
        "action": decision.action,
    }


async def run_inference_job(
    pipeline: ModerationPipeline,
    session_id: str,
    job: InferenceJob,
    debouncer: AsrDebouncer,
    sample_rate: int,
    count: Callable[[str], None] = lambda _name: None,
    on_stage: Optional[StageCallback] = None,
) -> tuple[SERResult, Optional[ModerationDecision]]:
    """Run SER, the ASR debounce and (if triggered) the rest of the pipeline on one job.

    Shared by the live worker and ``POST /sessions/{id}/analyze``.

    Returns:
        (ser_result, decision) — ``decision`` is None for the SER fast path
        (logged for latency analysis only) and for debounced chunks.
    """
    if on_stage is not None:
        await on_stage("emotion_detection")
    ser_result = await pipeline.analyze_emotion(job.pcm, sample_rate)
    count("ser_invocations")

    if not ser_result.triggered:
        # Fast path: allow.  Logged for latency analysis, not persisted/emitted.
        decision = await pipeline.process(
            job.pcm,
            session_id,
            sample_rate,
            start_chunk_idx=job.start_chunk_idx,
            end_chunk_idx=job.end_chunk_idx,
            ser_result=ser_result,
        )
        latency_logger.record(decision, chunk_index=job.chunk_index)
        return ser_result, None

    asr_window = debouncer.select(job)
    if asr_window is None:
        count("asr_debounced")
        return ser_result, None
    debouncer.commit(job.end_byte)
    count("asr_invocations")

    decision = await pipeline.process(
        job.pcm,
        session_id,
        sample_rate,
        rolling_pcm_window=asr_window,
        start_chunk_idx=job.start_chunk_idx,
        end_chunk_idx=job.end_chunk_idx,
        ser_result=ser_result,
        on_stage=on_stage,
    )
    latency_logger.record(decision, chunk_index=job.chunk_index)
    if on_stage is not None:
        await on_stage("decision")
    return ser_result, decision


class SessionInferenceWorker:
    """Runs the moderation pipeline for one WebSocket session off the receive loop.

    Args:
        session_id:     Session being moderated.
        pipeline:       Shared ModerationPipeline (real or explicitly mocked).
        send:           Coroutine sending a JSON message to the client.
        persist:        Coroutine persisting a ModerationDecision; returns the
                        Decision row id (None if persistence failed).
        count:          Callback incrementing a named counter (SessionStats field).
        queue_size:     Max pending jobs; the oldest is dropped when full.
        stale_after_s:  Jobs older than this when dequeued are dropped.
        min_new_asr_bytes: ASR debounce threshold (see :class:`AsrDebouncer`).
        sample_rate:    PCM sample rate.
        stop_timeout_s: Upper bound on :meth:`stop` waiting for an in-flight job.
    """

    def __init__(
        self,
        session_id: str,
        pipeline: ModerationPipeline,
        send: Callable[[dict], Awaitable[None]],
        persist: Callable[[ModerationDecision], Awaitable[Optional[int]]],
        count: Callable[[str], None],
        queue_size: int,
        stale_after_s: float,
        min_new_asr_bytes: int,
        sample_rate: int,
        stop_timeout_s: float = 10.0,
    ) -> None:
        self._session_id = session_id
        self._pipeline = pipeline
        self._send = send
        self._persist = persist
        self._count = count
        self._queue: asyncio.Queue[InferenceJob] = asyncio.Queue(maxsize=max(1, queue_size))
        self._stale_after_s = stale_after_s
        self._debouncer = AsrDebouncer(min_new_asr_bytes)
        self._sample_rate = sample_rate
        self._stop_timeout_s = stop_timeout_s
        self._task: Optional[asyncio.Task] = None
        self._last_stage = "idle"
        self._job_started_at = time.monotonic()
        self._persist_task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name=f"inference-{self._session_id}")

    async def stop(self) -> None:
        """Cancel the worker; pending jobs are discarded, an in-flight DB write completes.

        Safe to call from a task that is itself being cancelled (e.g. the
        WebSocket endpoint after a client disconnect): the wait is shielded and
        bounded by ``stop_timeout_s``.
        """
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        pending = {t for t in (task, self._persist_task) if t is not None and not t.done()}
        if not pending:
            return
        # asyncio.wait never cancels or re-raises from the tasks it waits on.
        with anyio.CancelScope(shield=True):
            _, still_running = await asyncio.wait(pending, timeout=self._stop_timeout_s)
        if still_running:
            logger.error(
                f"[InferenceWorker] session={self._session_id} did not stop within "
                f"{self._stop_timeout_s}s; abandoning {len(still_running)} task(s)"
            )

    async def _persist_shielded(self, decision: ModerationDecision):
        """Persist in a task of its own so cancelling the worker cannot split the transaction."""
        self._persist_task = asyncio.ensure_future(self._persist(decision))
        try:
            return await asyncio.shield(self._persist_task)
        finally:
            if self._persist_task.done():
                self._persist_task = None

    def submit(self, job: InferenceJob) -> None:
        """Enqueue without blocking; drop the oldest pending job if full."""
        if self._queue.full():
            dropped = self._queue.get_nowait()
            self._count("inference_dropped_overflow")
            logger.warning(
                f"[InferenceWorker] session={self._session_id} queue full — "
                f"dropped chunk {dropped.chunk_id}"
            )
        self._queue.put_nowait(job)

    async def _run(self) -> None:
        while True:
            job = await self._queue.get()
            if time.monotonic() - job.enqueued_at > self._stale_after_s:
                self._count("inference_dropped_stale")
                logger.debug(f"[InferenceWorker] session={self._session_id} dropped stale {job.chunk_id}")
                continue
            try:
                await self._process(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — one bad chunk must not kill the worker
                logger.error(f"[InferenceWorker] session={self._session_id} chunk {job.chunk_id} failed: {exc}")
            if self._queue.empty():
                await self._emit_stage("idle", job)

    async def _emit_stage(self, stage: str, job: InferenceJob) -> None:
        """Send ``processing_status`` on stage changes only (no per-chunk repeats)."""
        if stage == self._last_stage:
            return
        self._last_stage = stage
        elapsed_ms = (time.monotonic() - self._job_started_at) * 1000.0
        await self._send(processing_status_message(stage, self._session_id, job.chunk_index, elapsed_ms))

    async def _process(self, job: InferenceJob) -> None:
        self._job_started_at = time.monotonic()
        _, decision = await run_inference_job(
            self._pipeline,
            self._session_id,
            job,
            self._debouncer,
            self._sample_rate,
            count=self._count,
            on_stage=lambda stage: self._emit_stage(stage, job),
        )
        if decision is None:
            return
        decision_id = await self._persist_shielded(decision)
        await self._send(build_chunk_decision(decision, job))
        await self._send(build_moderation_event(
            decision, job, event_id=str(decision_id) if decision_id is not None else None
        ))
        self._count("decisions_emitted")
