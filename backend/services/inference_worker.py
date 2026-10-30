"""
services/inference_worker.py
───────────────────────
Per-session inference scheduling for the live WebSocket path.

The WebSocket receive loop must never wait on model inference, otherwise
audio frames back up in the socket while Whisper runs.  Instead, each speech
chunk becomes an :class:`InferenceJob` on a bounded per-session queue that a
single worker task drains (a pause long enough to end an utterance is
enqueued too, as one cheap non-speech marker):

    receive loop ──submit()──► asyncio.Queue(maxsize) ──► worker task
                     │                                     │
          full → drop oldest job               older than stale_after → drop
                                                           │
                                     SER ─► segmenter (utterance windows) ─► pipeline
                                                           │
                                       persist ◄── decision ──► moderation_event
                                                           └──► chunk_decision (shell intercept)

Each stage change is also reported as a ``processing_status`` message
(emotion_detection → transcription → toxicity_analysis → decision → idle),
deduplicated so consecutive fast-path chunks do not repeat the same stage.

ASR windows
───────────
Consecutive 500 ms chunks overlap by 250 ms; transcribing a window per
SER-triggered chunk would re-run Whisper on the same audio four times a
second.  A segmenter (``PIPELINE_ASR_SEGMENTATION``) decides when Whisper runs:

- :class:`UtteranceSegmenter` (default) — one call per utterance that
  contains at least one SER-triggered chunk, closed by
  ``PIPELINE_UTTERANCE_END_SILENCE_SECONDS`` of VAD non-speech or cut at
  ``PIPELINE_UTTERANCE_MAX_SECONDS`` (the next window overlaps the cut by
  ``PIPELINE_UTTERANCE_OVERLAP_SECONDS``).  Whole sentences reach the
  toxicity model instead of fragments.
- :class:`AsrDebouncer` (legacy, ``debounce``) — non-overlapping windows of
  at least ``PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS``, cut wherever they fall.

Either way the decision's seq range ends at the window's last speech chunk
and is extended back over the transcribed audio (``asr_window_range``).

Calm-speech fallback (D16)
──────────────────────────
With ``PIPELINE_ASR_FALLBACK`` set, the utterance segmenter also returns
utterances in which no chunk triggered SER (``AsrRequest.untriggered``), scored
by their strongest aggression probability.  :func:`admit_request` decides
whether one is transcribed: ``always`` sends every one, ``idle`` only when the
session queue is empty and no ASR call is in flight (:attr:`ModerationPipeline.asr_busy`),
so a calm utterance never delays a triggered decision.  They are counted in
``asr_fallback_invocations`` (also part of ``asr_invocations``) and
``asr_fallback_skipped``; their ``allow`` decisions are not emitted
(:func:`should_emit`).

Live transcript (D22)
─────────────────────
Every transcribed window is also sent as a ``transcript`` message
(:func:`build_transcript_message`), clean ones included, so the Console can
show everything that was said.  ``PIPELINE_TRANSCRIBE_ALL`` makes the fallback
``always``, so no calm utterance is skipped.  Clean fallback transcripts are
shown but stored only with ``PERSIST_CLEAN_TRANSCRIPTS`` (:func:`should_persist`).

Streaming partials (D23)
────────────────────────
With ``PIPELINE_PARTIAL_ASR`` on, the utterance segmenter also offers a
*partial* request while an utterance is still open: the audio so far, once it
holds ``PIPELINE_PARTIAL_MIN_SECONDS`` and then every
``PIPELINE_PARTIAL_INTERVAL_SECONDS`` of new audio.  :func:`run_partial` runs
it, inline, only when the session queue is empty and no ASR call is in
flight.  It then holds the worker like any ASR call (measured cost in D23).  A
partial that is masked or muted is sent at once as a ``chunk_decision``
(``"partial": true``) for the audio so far, so the shell can act before the
utterance ends.  It is not persisted and gets no ``moderation_event``.  Its
text also reaches the live transcript as a ``partial`` line.  The
whole-utterance decision then follows as usual.  It is never weaker than a
partial action already sent (:func:`keep_applied_action`), matching the shell,
which never downgrades a pending substitution (``decision_sync.rs``).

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
from dataclasses import dataclass, replace
from typing import Awaitable, Callable, Optional, Protocol

import anyio

from config.settings import settings
from utils.logger import logger
from views.moderation_events import moderation_event_payload, processing_status_message, transcript_payload
from models.decision import ModerationDecision
from pipeline.latency_logger import latency_logger
from utils.audio_level import normalize_level
from pipeline.moderation_pipeline import ModerationPipeline, StageCallback
from pipeline.ser_service import SERResult, aggression_result, ser_analysis_audio


#: Most → least severe; a later decision never lowers an action already sent (D23).
ACTION_RANK = {"mute": 4, "mask": 3, "flag_for_review": 2, "warn": 1, "allow": 0}
#: Actions the shell applies to audio (``decision_sync.rs``).
INTERCEPT_ACTIONS = ("mask", "mute")
_PAST = {"mask": "masked", "mute": "muted"}


@dataclass
class InferenceJob:
    """One VAD chunk plus the ASR context window captured at enqueue time.

    Non-speech chunks are enqueued as cheap markers (``is_speech=False``, no
    PCM) so the utterance segmenter sees silence in stream order.
    """

    chunk_id: str
    chunk_index: int
    pcm: bytes
    start_ms: float
    end_ms: float
    end_byte: int
    """Absolute byte offset (since session start) of the chunk's end."""
    window: bytes
    """Up to the ASR window of audio ending at ``end_byte``."""
    window_start_byte: int
    enqueued_at: float
    start_chunk_idx: int = 0
    """First absolute shell seq covered by ``pcm`` (inclusive)."""
    end_chunk_idx: int = 0
    """Last absolute shell seq covered by ``pcm`` (inclusive)."""
    is_speech: bool = True


@dataclass
class AsrRequest:
    """Audio a segmenter decided to transcribe, ending at ``job``'s last slot."""

    job: InferenceJob
    """Last speech chunk of the window: its seq range ends the decision range."""
    audio: bytes
    start_byte: int
    """Absolute byte offset of ``audio[0]``."""
    ser_result: SERResult
    """Strongest triggered SER result inside the window (untriggered: strongest aggression)."""
    reason: str
    """``utterance_end`` | ``max_length`` | ``flush`` | ``debounce``."""
    untriggered: bool = False
    """No chunk triggered SER: sent by the calm-speech ASR fallback (D16)."""
    partial: bool = False
    """The utterance is still open: transcribe the audio so far (D23)."""
    applied_action: Optional[str] = None
    """Strongest action (``mask`` / ``mute``) partials of this utterance already sent (D23)."""

    @property
    def event_job(self) -> InferenceJob:
        """``job`` with ``start_ms`` moved back to the start of the transcribed audio."""
        start_ms = self.start_byte / (settings.SAMPLE_RATE * settings.bytes_per_sample) * 1000.0
        return replace(self.job, start_ms=min(self.job.start_ms, start_ms))


def _slice_window(job: InferenceJob, start_byte: int) -> tuple[bytes, int]:
    """Audio of ``job.window`` from absolute ``start_byte`` (clamped to the window)."""
    start = min(max(start_byte, job.window_start_byte), job.end_byte)
    return job.window[start - job.window_start_byte:], start


class AsrSegmenter(Protocol):
    """Decides which audio goes to Whisper, one call per returned request."""

    @property
    def pending(self) -> bool:
        """True while a triggered window is waiting for its end."""

    @property
    def end_silence_bytes(self) -> Optional[int]:
        """Non-speech that closes a window, or None if silence is irrelevant."""

    def on_speech(self, job: InferenceJob, ser_result: SERResult) -> Optional[AsrRequest]: ...

    def on_silence(self, end_byte: int) -> Optional[AsrRequest]: ...

    def flush(self) -> Optional[AsrRequest]: ...

    def partial(self) -> Optional[AsrRequest]:
        """The open utterance so far, when a partial transcript is due (D23)."""

    def start_partial(self, request: AsrRequest) -> None:
        """``request`` (from :meth:`partial`) is being transcribed."""

    def record_partial(self, action: str) -> None:
        """Action the partial decision took; a ``mask`` / ``mute`` is sent to the shell."""


class AsrDebouncer:
    """Legacy segmentation: fixed, non-overlapping windows (``PIPELINE_ASR_SEGMENTATION=debounce``).

    Each SER-triggered chunk transcribes the audio since the previous ASR
    window, once at least ``min_new_bytes`` of it exist.  Sentences are cut
    wherever that threshold falls.
    """

    pending = False
    end_silence_bytes = None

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

    def on_speech(self, job: InferenceJob, ser_result: SERResult) -> Optional[AsrRequest]:
        if not ser_result.triggered:
            return None
        audio = self.select(job)
        if audio is None:
            return None
        self.commit(job.end_byte)
        return AsrRequest(job, audio, job.end_byte - len(audio), ser_result, "debounce")

    def on_silence(self, end_byte: int) -> Optional[AsrRequest]:
        return None

    def flush(self) -> Optional[AsrRequest]:
        return None

    def partial(self) -> Optional[AsrRequest]:
        return None

    def start_partial(self, request: AsrRequest) -> None:
        pass

    def record_partial(self, action: str) -> None:
        pass


class UtteranceSegmenter:
    """Transcribes whole utterances instead of fixed windows.

    Speech chunks extend the open utterance; it is transcribed once — only if
    at least one of its chunks triggered SER, or always with ``fallback`` — when

    - ``end_silence_bytes`` of non-speech follow its last speech chunk
      (``utterance_end``), or
    - it reaches ``max_bytes`` (``max_length``); the next window then starts
      ``overlap_bytes`` before the cut so a word on the cut is heard whole, or
    - the stream stops (:meth:`flush`).

    The request ends at the last speech chunk, so the decision's seq range
    (extended back over the audio by ``asr_window_range``) covers exactly the
    transcribed audio.  Untriggered utterances never reach Whisper unless
    ``fallback`` is set; they are then returned as ``untriggered`` requests
    carrying the chunk with the strongest aggression probability.

    With ``partial_mode`` (D23) :meth:`partial` also offers the open utterance
    so far, from ``partial_min_bytes`` and then every ``partial_interval_bytes``
    of new audio.  Partial actions recorded with :meth:`record_partial` travel
    on the utterance's final request as ``applied_action``.
    """

    def __init__(
        self,
        end_silence_bytes: int,
        max_bytes: int,
        overlap_bytes: int,
        fallback: bool = False,
        partial_mode: str = "off",
        partial_min_bytes: int = 0,
        partial_interval_bytes: int = 0,
    ) -> None:
        self._end_silence_bytes = max(0, end_silence_bytes)
        self._max_bytes = max(1, max_bytes)
        self._overlap_bytes = max(0, min(overlap_bytes, self._max_bytes // 2))
        self._fallback = fallback
        self._start_byte: Optional[int] = None
        self._last_job: Optional[InferenceJob] = None
        self._best: Optional[SERResult] = None
        self._calm: Optional[SERResult] = None
        self._partial_mode = partial_mode
        self._partial_min_bytes = max(1, partial_min_bytes)
        self._partial_interval_bytes = max(1, partial_interval_bytes)
        self._partial_end: Optional[int] = None
        self._applied: Optional[str] = None

    @property
    def pending(self) -> bool:
        return self._best is not None or (self._fallback and self._last_job is not None)

    @property
    def end_silence_bytes(self) -> int:
        return self._end_silence_bytes

    def on_speech(self, job: InferenceJob, ser_result: SERResult) -> Optional[AsrRequest]:
        if self._start_byte is None:
            self._start_byte = job.end_byte - len(job.pcm)
        self._last_job = job
        if ser_result.triggered and (self._best is None or ser_result.confidence > self._best.confidence):
            self._best = ser_result
        if self._fallback and not ser_result.triggered:
            calm = aggression_result(ser_result)
            if self._calm is None or calm.confidence > self._calm.confidence:
                self._calm = calm
        if job.end_byte - self._start_byte < self._max_bytes:
            return None
        request = self._request("max_length")
        # The utterance goes on: keep the tail as context for the next window.
        self._start_byte = job.end_byte - self._overlap_bytes
        self._best, self._calm, self._partial_end, self._applied = None, None, None, None
        return request

    def on_silence(self, end_byte: int) -> Optional[AsrRequest]:
        if self._last_job is None or end_byte - self._last_job.end_byte < self._end_silence_bytes:
            return None
        return self.flush("utterance_end")

    def flush(self, reason: str = "flush") -> Optional[AsrRequest]:
        request = self._request(reason)
        self._start_byte, self._last_job, self._best, self._calm = None, None, None, None
        self._partial_end, self._applied = None, None
        return request

    def partial(self) -> Optional[AsrRequest]:
        if self._partial_mode == "off" or self._last_job is None or self._start_byte is None:
            return None
        if self._best is None and self._partial_mode != "all":
            return None
        end = self._last_job.end_byte
        if end - self._start_byte < self._partial_min_bytes:
            return None
        if self._partial_end is not None and end - self._partial_end < self._partial_interval_bytes:
            return None
        request = self._request("partial")
        return replace(request, partial=True, applied_action=None) if request is not None else None

    def start_partial(self, request: AsrRequest) -> None:
        self._partial_end = request.job.end_byte

    def record_partial(self, action: str) -> None:
        if action in INTERCEPT_ACTIONS and ACTION_RANK[action] > ACTION_RANK.get(self._applied, 0):
            self._applied = action

    def _request(self, reason: str) -> Optional[AsrRequest]:
        if self._last_job is None or self._start_byte is None:
            return None
        if self._best is None and not self._fallback:
            return None
        audio, start = _slice_window(self._last_job, self._start_byte)
        if self._best is not None:
            return AsrRequest(self._last_job, audio, start, self._best, reason, applied_action=self._applied)
        # Every chunk was scored, so _calm is set unless the window held no speech.
        if self._calm is None:
            return None
        return AsrRequest(
            self._last_job, audio, start, self._calm, reason, untriggered=True, applied_action=self._applied
        )


def build_segmenter() -> AsrSegmenter:
    """Create the segmenter selected by ``PIPELINE_ASR_SEGMENTATION`` (read now)."""

    def to_bytes(seconds: float) -> int:
        return int(seconds * settings.SAMPLE_RATE) * settings.bytes_per_sample

    mode = settings.PIPELINE_ASR_SEGMENTATION.strip().lower()
    if mode == "debounce":
        return AsrDebouncer(to_bytes(settings.PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS))
    if mode != "utterance":
        raise ValueError(f"PIPELINE_ASR_SEGMENTATION must be 'utterance' or 'debounce', not {mode!r}")
    return UtteranceSegmenter(
        end_silence_bytes=to_bytes(settings.PIPELINE_UTTERANCE_END_SILENCE_SECONDS),
        max_bytes=to_bytes(settings.PIPELINE_UTTERANCE_MAX_SECONDS),
        overlap_bytes=to_bytes(settings.PIPELINE_UTTERANCE_OVERLAP_SECONDS),
        fallback=settings.asr_fallback_mode != "off",
        partial_mode=settings.PIPELINE_PARTIAL_ASR,
        partial_min_bytes=to_bytes(settings.PIPELINE_PARTIAL_MIN_SECONDS),
        partial_interval_bytes=to_bytes(settings.PIPELINE_PARTIAL_INTERVAL_SECONDS),
    )


def admit_request(
    request: Optional[AsrRequest],
    pipeline: ModerationPipeline,
    count: Callable[[str], None] = lambda _name: None,
    queue_empty: bool = True,
) -> Optional[AsrRequest]:
    """Apply the calm-speech fallback to an untriggered request; triggered ones always pass.

    The mode is ``settings.asr_fallback_mode`` (``always`` in live transcript
    mode, D22).  ``idle`` admits only when ``queue_empty`` (no chunk is waiting
    for this session) and no ASR call is in flight; a refused utterance is
    dropped.  Every closed window counts as one of the session's ``utterances``.
    """
    if request is None:
        return None
    count("utterances")
    if not request.untriggered:
        return request
    mode = settings.asr_fallback_mode
    if mode == "always" or (mode == "idle" and queue_empty and not pipeline.asr_busy):
        return request
    count("asr_fallback_skipped")
    return None


def should_emit(decision: ModerationDecision, request: AsrRequest) -> bool:
    """Whether a window's decision is sent as ``chunk_decision`` / ``moderation_event``: not a fallback ``allow``.

    Partial decisions (D23) never are; only their mask / mute reaches the shell
    (see :meth:`SessionInferenceWorker._emit_partial`).
    """
    return not request.partial and not (request.untriggered and decision.action == "allow")


def should_persist(decision: ModerationDecision, request: AsrRequest) -> bool:
    """Emitted decisions are stored; clean fallback ones only with PERSIST_CLEAN_TRANSCRIPTS (D22)."""
    if request.partial:
        return False
    return should_emit(decision, request) or settings.PERSIST_CLEAN_TRANSCRIPTS


def keep_applied_action(decision: ModerationDecision, applied: Optional[str]) -> ModerationDecision:
    """Raise a whole-utterance decision to the partial action already sent for it (D23).

    The shell never downgrades a pending mask / mute, so the stored and shown
    decision says what actually happened to the audio.
    """
    if applied is None or ACTION_RANK.get(decision.action, 0) >= ACTION_RANK[applied]:
        return decision
    return replace(
        decision,
        action=applied,
        reason=f"{decision.reason} Kept at {applied}: a partial transcript of this utterance was already {_PAST[applied]}.",
    )


def build_transcript_message(
    decision: ModerationDecision,
    request: AsrRequest,
    event_id: Optional[str] = None,
    persisted: bool = False,
) -> Optional[dict]:
    """The live ``transcript`` message for one ASR window (D22), or None if there is nothing to show.

    Sent for every transcribed window, clean or not; a window without text is
    shown only when it was acted on (e.g. an SER-only ``warn``).
    """
    if not decision.transcript.strip() and decision.action == "allow":
        return None
    job = request.event_job
    return {
        "type": "transcript",
        "payload": transcript_payload(
            decision,
            start_sec=job.start_ms / 1000.0,
            end_sec=job.end_ms / 1000.0,
            event_id=event_id,
            persisted=persisted,
            untriggered=request.untriggered,
            partial=request.partial,
        ),
    }


def asr_context_seconds() -> float:
    """Audio each job must carry (and the rolling buffer retain) for the active segmenter.

    Never shorter than the SER analysis window, which is cut from the same audio.
    """
    if settings.PIPELINE_ASR_SEGMENTATION.strip().lower() == "utterance":
        seconds = max(settings.PIPELINE_ASR_WINDOW_SECONDS, settings.PIPELINE_UTTERANCE_MAX_SECONDS)
    else:
        seconds = settings.PIPELINE_ASR_WINDOW_SECONDS
    return max(seconds, settings.PIPELINE_SER_WINDOW_SECONDS)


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


def build_chunk_decision(decision: ModerationDecision, job: InferenceJob, partial: bool = False) -> dict:
    """Serialise a decision for the native shell's delay-buffer intercept.

    Uses backend action names (``mute`` / ``mask`` / ...) and the decision's
    inclusive absolute shell-seq range, which the webview forwards unchanged to
    the ``register_moderation_decision`` IPC command.  An early decision from a
    partial transcript (D23) carries ``"partial": true``; the key is absent
    otherwise.
    """
    message = {
        "type": "chunk_decision",
        "chunk_id": job.chunk_id,
        "session_id": decision.session_id,
        "start_chunk_idx": decision.start_chunk_idx,
        "end_chunk_idx": decision.end_chunk_idx,
        "action": decision.action,
    }
    if partial:
        message["partial"] = True
    return message


async def run_inference_job(
    pipeline: ModerationPipeline,
    session_id: str,
    job: InferenceJob,
    segmenter: AsrSegmenter,
    sample_rate: int,
    count: Callable[[str], None] = lambda _name: None,
    on_stage: Optional[StageCallback] = None,
    queue_empty: Callable[[], bool] = lambda: True,
    partials: bool = True,
) -> tuple[SERResult, Optional[ModerationDecision], Optional[AsrRequest]]:
    """Run SER on one speech job, feed the segmenter, and run ASR if it asks for it.

    Shared by the live worker and ``POST /sessions/{id}/analyze``.
    ``queue_empty`` feeds :func:`admit_request` for ``PIPELINE_ASR_FALLBACK=idle``
    and :func:`run_partial`; ``partials=False`` skips partial transcripts
    (uploads have no delay buffer to beat).

    Returns:
        (ser_result, decision, request) — ``decision`` and ``request`` are None
        unless this chunk closed an ASR window or ran a partial
        (``request.partial``).  SER fast-path decisions are logged for latency
        analysis only.
    """
    if on_stage is not None:
        await on_stage("emotion_detection")
    ser_audio = ser_analysis_audio(
        job.pcm, job.window, pipeline.config.ser_window_seconds, sample_rate, settings.bytes_per_sample
    )
    ser_result = await pipeline.analyze_emotion(ser_audio, sample_rate)
    count("ser_invocations")

    if not ser_result.triggered:
        # Fast path: allow.  Logged for latency analysis, not persisted/emitted.
        fast = await pipeline.process(
            job.pcm,
            session_id,
            sample_rate,
            start_chunk_idx=job.start_chunk_idx,
            end_chunk_idx=job.end_chunk_idx,
            ser_result=ser_result,
        )
        latency_logger.record(fast, chunk_index=job.chunk_index)

    request = segmenter.on_speech(job, ser_result)
    if request is None:
        if ser_result.triggered:
            count("asr_debounced")
        if not partials:
            return ser_result, None, None
        decision, request = await run_partial(
            pipeline, session_id, segmenter, sample_rate, count, on_stage, queue_empty()
        )
        return ser_result, decision, request
    request = admit_request(request, pipeline, count, queue_empty())
    if request is None:
        return ser_result, None, None
    decision = await run_asr_request(pipeline, session_id, request, sample_rate, count, on_stage)
    return ser_result, decision, request


def asr_input_audio(pcm: bytes) -> bytes:
    """Audio Whisper gets for one window: level-normalized unless PIPELINE_INPUT_NORMALIZE is off (D21)."""
    if not settings.PIPELINE_INPUT_NORMALIZE:
        return pcm
    return normalize_level(pcm, settings.PIPELINE_INPUT_TARGET_DBFS, settings.PIPELINE_INPUT_MAX_GAIN_DB)


async def run_partial(
    pipeline: ModerationPipeline,
    session_id: str,
    segmenter: AsrSegmenter,
    sample_rate: int,
    count: Callable[[str], None] = lambda _name: None,
    on_stage: Optional[StageCallback] = None,
    queue_empty: bool = True,
) -> tuple[Optional[ModerationDecision], Optional[AsrRequest]]:
    """Transcribe the open utterance so far when a partial is due and nothing waits (D23).

    A due partial is skipped (``asr_partial_skipped``) while a chunk is queued
    or any ASR call is in flight; the next chunk offers it again.  It runs
    inline: the worker waits for it like any other ASR call.  Run beside the job
    loop instead, partials mostly finished after their utterance had closed and
    slowed every other stage on a loaded laptop (D23).
    """
    request = segmenter.partial()
    if request is None:
        return None, None
    if not queue_empty or pipeline.asr_busy:
        count("asr_partial_skipped")
        return None, None
    segmenter.start_partial(request)
    decision = await run_asr_request(pipeline, session_id, request, sample_rate, count, on_stage)
    segmenter.record_partial(decision.action)
    return decision, request


async def run_asr_request(
    pipeline: ModerationPipeline,
    session_id: str,
    request: AsrRequest,
    sample_rate: int,
    count: Callable[[str], None] = lambda _name: None,
    on_stage: Optional[StageCallback] = None,
) -> ModerationDecision:
    """Transcribe one segmenter window and run toxicity + decision on it."""
    count("asr_invocations")
    if request.partial:
        count("asr_partial_invocations")
    elif request.untriggered:
        count("asr_fallback_invocations")
    job = request.job
    logger.debug(
        f"[InferenceWorker] session={session_id} ASR on {len(request.audio)} B "
        f"ending at seq {job.end_chunk_idx} ({request.reason})"
    )
    decision = await pipeline.process(
        job.pcm,
        session_id,
        sample_rate,
        rolling_pcm_window=asr_input_audio(request.audio),
        start_chunk_idx=job.start_chunk_idx,
        end_chunk_idx=job.end_chunk_idx,
        ser_result=request.ser_result,
        on_stage=on_stage,
        transcribe_untriggered=request.untriggered,
    )
    decision = keep_applied_action(decision, request.applied_action)
    latency_logger.record(decision, chunk_index=job.chunk_index)
    if on_stage is not None:
        await on_stage("decision")
    return decision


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
        sample_rate:    PCM sample rate.
        segmenter:      ASR windowing (default: :func:`build_segmenter`).
        idle_flush_s:   Transcribe a pending utterance when no job arrives for
                        this long (the client stopped streaming mid-utterance).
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
        sample_rate: int,
        segmenter: Optional[AsrSegmenter] = None,
        idle_flush_s: float = 1.0,
        stop_timeout_s: float = 10.0,
    ) -> None:
        self._session_id = session_id
        self._pipeline = pipeline
        self._send = send
        self._persist = persist
        self._count = count
        self._queue: asyncio.Queue[InferenceJob] = asyncio.Queue(maxsize=max(1, queue_size))
        self._stale_after_s = stale_after_s
        self._segmenter = segmenter or build_segmenter()
        self._idle_flush_s = idle_flush_s
        self._sample_rate = sample_rate
        self._stop_timeout_s = stop_timeout_s
        self._task: Optional[asyncio.Task] = None
        self._last_stage = "idle"
        self._job_started_at = time.monotonic()
        self._persist_task: Optional[asyncio.Task] = None
        self._last_speech_end_byte: Optional[int] = None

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
        if job.is_speech:
            self._last_speech_end_byte = job.end_byte

    def submit_silence(self, job: InferenceJob) -> None:
        """Report a non-speech chunk; enqueues one marker per pause, once it is long enough."""
        silence_bytes = self._segmenter.end_silence_bytes
        if silence_bytes is None or self._last_speech_end_byte is None:
            return
        if job.end_byte - self._last_speech_end_byte < silence_bytes:
            return
        self._last_speech_end_byte = None
        self.submit(replace(job, is_speech=False, pcm=b"", window=b""))

    async def _run(self) -> None:
        while True:
            try:
                job = await self._next_job()
            except asyncio.TimeoutError:
                # Stream went quiet mid-utterance: transcribe what we have.
                await self._run_request(self._segmenter.flush())
                continue
            if job.is_speech and time.monotonic() - job.enqueued_at > self._stale_after_s:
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

    async def _next_job(self) -> InferenceJob:
        """Next queued job; raises TimeoutError if an utterance is pending and the queue stays empty."""
        if not self._segmenter.pending:
            return await self._queue.get()
        return await asyncio.wait_for(self._queue.get(), timeout=self._idle_flush_s)

    async def _emit_stage(self, stage: str, job: InferenceJob) -> None:
        """Send ``processing_status`` on stage changes only (no per-chunk repeats)."""
        if stage == self._last_stage:
            return
        self._last_stage = stage
        elapsed_ms = (time.monotonic() - self._job_started_at) * 1000.0
        await self._send(processing_status_message(stage, self._session_id, job.chunk_index, elapsed_ms))

    async def _process(self, job: InferenceJob) -> None:
        self._job_started_at = time.monotonic()
        if not job.is_speech:
            await self._run_request(self._segmenter.on_silence(job.end_byte))
            return
        _, decision, request = await run_inference_job(
            self._pipeline,
            self._session_id,
            job,
            self._segmenter,
            self._sample_rate,
            count=self._count,
            on_stage=lambda stage: self._emit_stage(stage, job),
            queue_empty=self._queue.empty,
        )
        if decision is not None and request is not None:
            await self._emit_decision(decision, request)

    async def _run_request(self, request: Optional[AsrRequest]) -> None:
        """Transcribe a window closed by silence or an idle flush."""
        request = admit_request(request, self._pipeline, self._count, self._queue.empty())
        if request is None:
            return
        if time.monotonic() - request.job.enqueued_at > self._stale_after_s:
            self._count("inference_dropped_stale")
            logger.debug(f"[InferenceWorker] session={self._session_id} dropped stale utterance")
            return
        self._job_started_at = time.monotonic()
        try:
            decision = await run_asr_request(
                self._pipeline,
                self._session_id,
                request,
                self._sample_rate,
                count=self._count,
                on_stage=lambda stage: self._emit_stage(stage, request.job),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[InferenceWorker] session={self._session_id} utterance ASR failed: {exc}")
            return
        await self._emit_decision(decision, request)
        if self._queue.empty():
            await self._emit_stage("idle", request.job)

    async def _emit_decision(self, decision: ModerationDecision, request: AsrRequest) -> None:
        if request.partial:
            await self._emit_partial(decision, request)
            return
        emit = should_emit(decision, request)
        decision_id = await self._persist_shielded(decision) if should_persist(decision, request) else None
        event_id = str(decision_id) if decision_id is not None else None
        if emit:
            job = request.event_job
            event_id = event_id or str(uuid.uuid4())
            await self._send(build_chunk_decision(decision, job))
            await self._send(build_moderation_event(decision, job, event_id=event_id))
            self._count("decisions_emitted")
        transcript = build_transcript_message(
            decision, request, event_id=event_id if emit else None, persisted=decision_id is not None
        )
        if transcript is not None:
            await self._send(transcript)
            self._count("transcripts_emitted")

    async def _emit_partial(self, decision: ModerationDecision, request: AsrRequest) -> None:
        """Early ``chunk_decision`` for a masked / muted partial, and its live transcript line (D23)."""
        if decision.action in INTERCEPT_ACTIONS:
            await self._send(build_chunk_decision(decision, request.event_job, partial=True))
            self._count("partial_decisions_emitted")
        transcript = build_transcript_message(decision, request)
        if transcript is not None and decision.transcript.strip():
            await self._send(transcript)
