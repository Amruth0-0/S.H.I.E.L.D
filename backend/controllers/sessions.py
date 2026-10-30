"""
controllers/sessions.py
──────────────────
Per-session moderation events and offline analysis, in the frontend's
``ModerationEvent`` vocabulary (frontend/src/services/api.service.ts).

Endpoints
─────────
  GET  /sessions/{session_id}/events        Session decisions as ModerationEvents (oldest first).
  POST /sessions/{session_id}/analyze       Moderate an uploaded audio file (raw request body).
  POST /sessions/{session_id}/analyze-text  Moderate typed text.

Design
──────
- JWT required on every endpoint.
- Reads follow /history (auth/permissions.py): owner or admin; any other
  session is reported as 404 so existence is not leaked.
- Writes (analyze, analyze-text) follow /moderation/audio: the decision is
  attached to a session owned by the caller, created on first use; another
  user's session is a 404.
- ``analyze`` takes the file as the raw request body (``Content-Type`` names
  the format; see services/audio_file.py), decodes it to 16 kHz mono PCM and
  replays it through the live path's stages: 500 ms / 250 ms-overlap chunks
  (AudioChunker) → VAD → SER → utterance segmenter → ASR → guard → toxicity → decision
  engine (services.inference_worker.run_inference_job).  Triggered decisions (and
  non-allow calm-speech fallback decisions, D16) are persisted exactly like
  live ones and returned as events.
- Uploads may exceed MAX_REQUEST_BODY_BYTES: the body is capped at
  MAX_UPLOAD_BYTES (main.py exempts this route from the global cap) and the
  decoded audio at MAX_UPLOAD_AUDIO_SECONDS.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from services.audio_buffer import RollingAudioBuffer
from services.chunk_processor import AudioChunker
from config.settings import settings
from services.inference_worker import (
    AsrRequest,
    InferenceJob,
    asr_context_seconds,
    admit_request,
    build_segmenter,
    run_asr_request,
    run_inference_job,
    should_emit,
)
from utils.logger import logger
from views.moderation_events import decision_row_event, moderation_event_payload
from services.vad import build_vad
from auth.jwt_handler import get_current_user
from auth.permissions import can_read_session, user_id_of
from models import crud
from models.session import get_db
from models.decision import ModerationDecision
from pipeline.factory import get_pipeline_runtime_async
from pipeline.ser_service import SERResult
from services.audio_file import AudioDecodeError, decode_audio_upload

from views.sessions import (
    ModerationEventOut,
    AnalyzeResult,
    AnalyzeTextRequest,
    _summarise,
)

router = APIRouter(prefix="/sessions", tags=["Sessions"])


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _readable_session_or_404(db: AsyncSession, session_id: str, claims: dict):
    session = await crud.get_session_record(db, session_id)
    if session is None or not can_read_session(claims, session.user_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found.")
    return session


async def _owned_session(db: AsyncSession, session_id: str, claims: dict):
    """Return (session row, created) for a session owned by the caller; 404 if someone else's."""
    user_id = user_id_of(claims)
    session = await crud.get_session_record(db, session_id)
    if session is not None:
        if session.user_id is None or session.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found.")
        return session, False
    return await crud.create_session_record(db, session_id=session_id, user_id=user_id), True


async def _ready_pipeline():
    runtime = await get_pipeline_runtime_async()
    if not runtime.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Moderation models unavailable: {runtime.failure_summary()}",
        )
    return runtime.pipeline


async def _read_capped_body(request: Request, limit: int) -> bytes:
    body = bytearray()
    async for part in request.stream():
        body.extend(part)
        if len(body) > limit:
            raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="Upload too large.")
    return bytes(body)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get(
    "/{session_id}/events",
    response_model=List[ModerationEventOut],
    summary="Moderation events for a session",
    description="Persisted decisions for the session as ModerationEvents, oldest first.",
    responses={401: {"description": "Unauthorized."}, 404: {"description": "Session not found."}},
)
async def list_session_events(
    session_id: str,
    limit: int = Query(500, ge=1, le=2000, description="Maximum events to return."),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> List[dict]:
    await _readable_session_or_404(db, session_id, current_user)
    rows = await crud.list_session_decisions_chronological(db, session_id, limit=limit)
    return [decision_row_event(row) for row in rows]


@router.post(
    "/{session_id}/analyze",
    response_model=AnalyzeResult,
    summary="Moderate an uploaded audio file",
    description=(
        "Send the audio file as the raw request body. WAV / FLAC / MP3 (any rate, "
        "any channels) are decoded and resampled; raw 16 kHz mono s16le PCM is accepted "
        "as application/octet-stream. The audio runs through the live pipeline in "
        "500 ms / 250 ms-overlap chunks; triggered decisions are persisted and returned."
    ),
    responses={
        401: {"description": "Unauthorized."},
        404: {"description": "Session belongs to another user."},
        413: {"description": "File larger than MAX_UPLOAD_BYTES or longer than MAX_UPLOAD_AUDIO_SECONDS."},
        415: {"description": "Not decodable audio."},
        503: {"description": "Moderation models are not loaded."},
    },
)
async def analyze_audio(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> AnalyzeResult:
    if not 1 <= len(session_id) <= 128:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid session id.")
    session, created = await _owned_session(db, session_id, current_user)
    pipeline = await _ready_pipeline()

    body = await _read_capped_body(request, settings.MAX_UPLOAD_BYTES)
    try:
        pcm = decode_audio_upload(body, request.headers.get("content-type", ""))
    except AudioDecodeError as exc:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc))
    duration_sec = len(pcm) / settings.bytes_per_sample / settings.SAMPLE_RATE
    if duration_sec > settings.MAX_UPLOAD_AUDIO_SECONDS:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio is {duration_sec:.1f}s; the limit is {settings.MAX_UPLOAD_AUDIO_SECONDS:.0f}s.",
        )

    logger.info(f"[POST /sessions/{session_id}/analyze] {len(body)} B upload → {duration_sec:.2f}s PCM")
    started = time.perf_counter()

    chunker = AudioChunker(session_id)
    asr_window_seconds = asr_context_seconds()
    buffer = RollingAudioBuffer(session_id, history_seconds=asr_window_seconds)
    segmenter = build_segmenter()
    vad = build_vad()
    asr_window_bytes = int(asr_window_seconds * settings.SAMPLE_RATE) * settings.bytes_per_sample

    decisions: List[tuple[ModerationDecision, dict]] = []

    async def record(decision: ModerationDecision, request: AsrRequest) -> None:
        if not should_emit(decision, request):
            return
        row, _ = await crud.persist_moderation_event(db, decision)
        job = request.event_job
        decisions.append((decision, moderation_event_payload(
            decision,
            event_id=str(row.id),
            chunk_id=job.chunk_id,
            start_sec=job.start_ms / 1000.0,
            end_sec=job.end_ms / 1000.0,
        )))

    best_ser: Optional[SERResult] = None
    chunks = speech_chunks = 0
    step = settings.step_bytes

    # Feed 250 ms frames with consecutive seqs, as the native shell does live.
    for seq, offset in enumerate(range(0, len(pcm), step)):
        chunker.ingest(seq, pcm[offset:offset + step], buffer)
        for chunk in chunker.process_buffer(buffer):
            chunks += 1
            is_speech, _ = vad.is_speech_chunk(chunk["pcm_data"])
            end_byte = (chunk["start_sample"] + chunk["sample_count"]) * settings.bytes_per_sample
            if not is_speech:
                request = admit_request(segmenter.on_silence(end_byte), pipeline)
                if request is not None:
                    await record(await run_asr_request(pipeline, session_id, request, settings.SAMPLE_RATE), request)
                continue
            speech_chunks += 1
            window, window_start = buffer.recent_audio(end_byte, asr_window_bytes)
            job = InferenceJob(
                chunk_id=chunk["chunk_id"],
                chunk_index=chunks - 1,
                pcm=chunk["pcm_data"],
                start_ms=chunk["start_ms"],
                end_ms=chunk["end_ms"],
                end_byte=end_byte,
                window=window,
                window_start_byte=window_start,
                enqueued_at=time.monotonic(),
                start_chunk_idx=chunk["start_chunk_idx"],
                end_chunk_idx=chunk["end_chunk_idx"],
            )
            ser_result, decision, request = await run_inference_job(
                pipeline, session_id, job, segmenter, settings.SAMPLE_RATE, partials=False
            )
            if best_ser is None or ser_result.confidence > best_ser.confidence:
                best_ser = ser_result
            if decision is not None and request is not None:
                await record(decision, request)

    # The upload ended mid-utterance: transcribe what is left.
    request = admit_request(segmenter.flush(), pipeline)
    if request is not None:
        await record(await run_asr_request(pipeline, session_id, request, settings.SAMPLE_RATE), request)

    session.bytes_received += len(pcm)
    session.chunks_produced += chunks
    session.speech_chunks += speech_chunks
    if created:
        # An upload-only session has no live stream to close later.
        session.is_active = False
        session.ended_at = datetime.now(timezone.utc)

    logger.info(
        f"[POST /sessions/{session_id}/analyze] {chunks} chunks ({speech_chunks} speech) → "
        f"{len(decisions)} decisions in {(time.perf_counter() - started) * 1000:.0f}ms"
    )
    return _summarise(
        session_id, decisions, best_ser,
        chunks=chunks, speech_chunks=speech_chunks, duration_sec=duration_sec,
    )


@router.post(
    "/{session_id}/analyze-text",
    response_model=AnalyzeResult,
    summary="Moderate typed text",
    description=(
        "Classify the text with the toxicity model and apply the decision engine's "
        "text-only rules (fusion = P(toxic)). The decision is persisted to the session."
    ),
    responses={
        401: {"description": "Unauthorized."},
        404: {"description": "Session belongs to another user."},
        503: {"description": "Moderation models are not loaded."},
    },
)
async def analyze_text(
    session_id: str,
    body: AnalyzeTextRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> AnalyzeResult:
    if not 1 <= len(session_id) <= 128:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid session id.")
    session, created = await _owned_session(db, session_id, current_user)
    pipeline = await _ready_pipeline()

    decision = await pipeline.process_text(body.text, session_id)
    row, _ = await crud.persist_moderation_event(db, decision)
    if created:
        session.is_active = False
        session.ended_at = datetime.now(timezone.utc)

    event = moderation_event_payload(decision, event_id=str(row.id), start_sec=0.0, end_sec=0.0)
    return _summarise(session_id, [(decision, event)], None, chunks=0, speech_chunks=0, duration_sec=0.0)
