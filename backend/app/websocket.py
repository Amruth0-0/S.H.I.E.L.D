"""
app/websocket.py
────────────────
WebSocket endpoint for real-time PCM audio streaming.

Changes from Phase 1
────────────────────
- Token validation now accepts both:
    a) Legacy static secret (AUTH_SECRET_TOKEN) — backwards-compatible.
    b) JWT access token (preferred for Phase 2 auth) — via verify_websocket_token().
  If either matches, the connection is accepted.
- Session creation is persisted to the database via db/crud.create_session_record().
- Session close/stats are persisted to the database on disconnect.
- user_id is extracted from JWT claims if available and linked to the session row.
- DB calls are wrapped in background coroutines so they never block the audio stream.

Live moderation (Phase 2)
─────────────────────────
- Speech chunks (post-VAD) are handed to a per-session SessionInferenceWorker
  (app/inference_worker.py) through a bounded queue, so inference never blocks
  the receive loop.  The worker runs the default pipeline built by
  pipeline/factory.py (real models unless PIPELINE_MODE=mock).
- Triggered decisions are persisted via crud.persist_moderation_event, logged
  via latency_logger.record, and emitted twice: ``chunk_decision`` (backend
  action + inclusive absolute shell-seq range, consumed by the native shell's
  delay-buffer intercept) and ``moderation_event`` (dashboard).
- ``chunk_processed`` acknowledges a speech chunk with its own seq range only;
  it no longer carries an action (decisions arrive asynchronously).
- If the pipeline is not ready (models failed to load) the socket is closed
  with 1011 after an ``error`` message — audio is never silently unmoderated.
"""

import asyncio
import struct
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query, status
from typing import Optional
from app.config import settings
from app.logger import logger
from app.session_manager import session_manager
from app.audio_buffer import RollingAudioBuffer
from app.chunk_processor import AudioChunker
from app.inference_worker import InferenceJob, SessionInferenceWorker
from app.vad import vad_detector
from auth.jwt_handler import verify_websocket_token
from pipeline.decision_engine import ModerationDecision
from pipeline.factory import get_pipeline_runtime_async

# First 4 bytes of every webm/Matroska stream (EBML header ID).
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"

router = APIRouter()


@router.websocket("/ws")
async def generic_websocket_endpoint(websocket: WebSocket):
    """
    Generic WebSocket endpoint for health / control signals on app mount.
    Once a session is created, the client reconnects to /ws/audio/{session_id}.
    """
    await websocket.accept()
    logger.info("[WS] Client connected to generic /ws endpoint")
    try:
        await websocket.send_json({
            "type": "connection_established",
            "message": "S.H.I.E.L.D. WebSocket Service Ready"
        })
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if "text" in message and message["text"]:
                if message["text"] == "ping":
                    await websocket.send_json({"type": "pong"})
            elif "bytes" in message and message["bytes"]:
                logger.debug(f"[WS] Received {len(message['bytes'])} binary bytes on generic /ws endpoint — ignoring.")
    except WebSocketDisconnect:
        logger.info("[WS] Client disconnected from generic /ws endpoint")
    except Exception as e:
        logger.debug(f"[WS] Generic endpoint exception: {e}")


def _validate_ws_token(token: Optional[str]) -> tuple[bool, Optional[dict]]:
    """
    Validate a WebSocket token.

    Accepts either:
    1. A valid JWT access token (Phase 2 preferred path).
    2. The legacy static AUTH_SECRET_TOKEN (Phase 1 backwards-compat path).

    Returns (is_valid, jwt_claims_or_None).
    """
    # Try JWT first
    claims = verify_websocket_token(token)
    if claims is not None:
        return True, claims

    # Fall back to static secret
    if session_manager.validate_token(token):
        return True, None

    return False, None


async def _persist_session_open(session_id: str, user_id: Optional[int]) -> None:
    """Persist session creation to DB — called as fire-and-forget background task."""
    try:
        from db.session import AsyncSessionLocal
        from db import crud as db_crud
        async with AsyncSessionLocal() as db:
            existing = await db_crud.get_session_record(db, session_id)
            if existing is None:
                await db_crud.create_session_record(db, session_id=session_id, user_id=user_id)
                await db_crud.create_audit_entry(
                    db,
                    event_type="session_created",
                    session_id=session_id,
                    payload={"session_id": session_id, "user_id": user_id},
                )
            await db.commit()
    except Exception as exc:
        logger.error(f"[WS] Failed to persist session record for '{session_id}': {exc}")


async def _persist_session_close(
    session_id: str,
    bytes_received: int,
    chunks_produced: int,
    speech_chunks: int,
    dropped_chunks: int,
) -> None:
    """Persist session final stats and audit log — called as fire-and-forget background task."""
    try:
        from db.session import AsyncSessionLocal
        from db import crud as db_crud
        async with AsyncSessionLocal() as db:
            await db_crud.update_session_stats(
                db,
                session_id=session_id,
                bytes_received=bytes_received,
                chunks_produced=chunks_produced,
                speech_chunks=speech_chunks,
                dropped_chunks=dropped_chunks,
                is_active=False,
            )
            await db_crud.close_session_record(db, session_id)
            await db_crud.create_audit_entry(
                db,
                event_type="session_ended",
                session_id=session_id,
                payload={
                    "session_id": session_id,
                    "bytes_received": bytes_received,
                    "chunks_produced": chunks_produced,
                    "speech_chunks": speech_chunks,
                    "dropped_chunks": dropped_chunks,
                },
            )
            await db.commit()
    except Exception as exc:
        logger.error(f"[WS] Failed to persist session end stats for '{session_id}': {exc}")


async def _persist_decision(session_id: str, decision: ModerationDecision) -> None:
    """Persist a moderation decision + audit entry; failures are logged, not raised."""
    try:
        from db.session import AsyncSessionLocal
        from db import crud as db_crud
        async with AsyncSessionLocal() as db:
            if await db_crud.get_session_record(db, session_id) is None:
                await db_crud.create_session_record(db, session_id=session_id)
            await db_crud.persist_moderation_event(db, decision)
            await db.commit()
    except Exception as exc:
        logger.error(f"[WS] Failed to persist decision for '{session_id}': {exc}")


@router.websocket("/ws/audio/{session_id}")
async def websocket_audio_endpoint(
    websocket: WebSocket,
    session_id: str,
    token: Optional[str] = Query(None)
):
    """
    WebSocket endpoint for real-time PCM audio streaming.
    Accepts raw 16kHz 16-bit mono PCM binary frames directly from client/native shell.
    """
    # 1. Validate Authentication Token (JWT or legacy static secret)
    is_valid, jwt_claims = _validate_ws_token(token)
    if not is_valid:
        logger.warning(f"Rejecting unauthorized WebSocket connection for session_id: {session_id}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized: Invalid token")
        return

    await websocket.accept()

    # Fail closed: never accept audio we cannot moderate.
    runtime = await get_pipeline_runtime_async()
    if not runtime.ready:
        logger.error(f"[WS] Rejecting session '{session_id}': pipeline not ready — {runtime.failure_summary()}")
        await websocket.send_json({
            "type": "error",
            "payload": {
                "code": "models_unavailable",
                "message": f"Moderation models unavailable: {runtime.failure_summary()}",
                "pipeline": runtime.describe(),
            },
        })
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR, reason="Moderation models unavailable")
        return

    # 2. Register Session in memory
    session = session_manager.create_session(session_id, token)
    if not session:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Session creation failed")
        return

    # 3. Extract user_id from JWT claims if available
    user_id: Optional[int] = None
    if jwt_claims and "sub" in jwt_claims:
        try:
            user_id = int(jwt_claims["sub"])
        except (ValueError, TypeError):
            pass

    # 4. Persist session record to database (fire-and-forget)
    open_task = asyncio.create_task(_persist_session_open(session_id, user_id))

    buffer = RollingAudioBuffer(session_id=session_id)
    chunker = AudioChunker(session_id=session_id)

    # Starlette sends must not interleave between the receive loop and the worker.
    send_lock = asyncio.Lock()

    async def send_json(message: dict) -> None:
        async with send_lock:
            await websocket.send_json(message)

    async def send_from_worker(message: dict) -> None:
        try:
            await send_json(message)
        except Exception as exc:  # client gone mid-inference
            logger.debug(f"[WS] Could not deliver {message.get('type')} to '{session_id}': {exc}")

    async def persist(decision: ModerationDecision) -> None:
        await open_task  # the session row must exist before decisions reference it
        await _persist_decision(session_id, decision)

    asr_window_bytes = int(settings.PIPELINE_ASR_WINDOW_SECONDS * settings.SAMPLE_RATE) * settings.bytes_per_sample
    worker = SessionInferenceWorker(
        session_id=session_id,
        pipeline=runtime.pipeline,
        send=send_from_worker,
        persist=persist,
        count=lambda name: session_manager.increment(session, name),
        queue_size=settings.PIPELINE_INFERENCE_QUEUE_SIZE,
        stale_after_s=settings.PIPELINE_STALE_CHUNK_SECONDS,
        min_new_asr_bytes=int(settings.PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS * settings.SAMPLE_RATE)
        * settings.bytes_per_sample,
        sample_rate=settings.SAMPLE_RATE,
    )
    worker.start()

    logger.info(f"WebSocket client connected: session_id='{session_id}'")

    try:
        # Initial Connection Acknowledgment
        await send_json({
            "type": "connection_established",
            "session_id": session_id,
            "sample_rate": settings.SAMPLE_RATE,
            "chunk_duration_ms": settings.CHUNK_DURATION_MS,
            "overlap_ms": settings.CHUNK_OVERLAP_MS
        })

        while True:
            # 5. Receive WebSocket frame (handling both text control & binary PCM data)
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if "text" in message and message["text"]:
                if message["text"] == "ping":
                    await send_json({"type": "pong"})
                continue

            data = message.get("bytes")
            if not data:
                continue

            # ── Wire contract: [uint32-LE shell seq (4 B)][PCM payload] ──────
            if data[:4] == _EBML_MAGIC:
                # Encoded webm/Matroska (e.g. a MediaRecorder client), not
                # seq-headed PCM. Reading its bytes as a seq would show up as
                # huge seq gaps / dropped frames, so refuse the stream.
                logger.error(
                    f"[WS] session='{session_id}' sent webm, not "
                    "[uint32 LE seq][16 kHz mono i16 PCM] frames — closing"
                )
                await websocket.close(
                    code=status.WS_1003_UNSUPPORTED_DATA,
                    reason="Expected [uint32 LE seq][16 kHz mono i16 PCM] frames",
                )
                break
            if len(data) < 4:
                logger.warning("[WS] Truncated frame (no seq header) — dropped")
                continue
            if (len(data) - 4) % settings.bytes_per_sample:
                logger.warning(
                    f"[WS] Frame payload of {len(data) - 4} B is not whole i16 "
                    "samples (not PCM?) — dropped"
                )
                continue

            seq = struct.unpack_from("<I", data, 0)[0]
            pcm = data[4:]

            # Update session metrics
            session.bytes_received += len(pcm)

            # 6. Append to Rolling Buffer (chunker tracks seq ↔ byte mapping
            #    and counts seq gaps as dropped frames)
            chunker.ingest(seq, pcm, buffer)
            session.dropped_chunks = chunker.dropped_frames

            # 7. Extract fixed 500ms / 250ms overlap chunks
            new_chunks = chunker.process_buffer(buffer)

            for chunk in new_chunks:
                session.chunks_produced += 1

                # 8. Apply Voice Activity Detection (VAD)
                is_speech, speech_ratio = vad_detector.is_speech_chunk(chunk["pcm_data"])

                if is_speech:
                    session_manager.increment(session, "speech_chunks")
                    end_byte = (chunk["start_sample"] + chunk["sample_count"]) * settings.bytes_per_sample
                    window, window_start = buffer.recent_audio(end_byte, asr_window_bytes)
                    worker.submit(InferenceJob(
                        chunk_id=chunk["chunk_id"],
                        chunk_index=session.chunks_produced - 1,
                        pcm=chunk["pcm_data"],
                        start_ms=chunk["start_ms"],
                        end_ms=chunk["end_ms"],
                        end_byte=end_byte,
                        window=window,
                        window_start_byte=window_start,
                        enqueued_at=time.monotonic(),
                        start_chunk_idx=chunk["start_chunk_idx"],
                        end_chunk_idx=chunk["end_chunk_idx"],
                    ))

                    await send_json({
                        "type": "chunk_processed",
                        "chunk_id": chunk["chunk_id"],
                        "session_id": session_id,
                        "start_ms": chunk["start_ms"],
                        "end_ms": chunk["end_ms"],
                        "start_chunk_idx": chunk["start_chunk_idx"],
                        "end_chunk_idx": chunk["end_chunk_idx"],
                        "is_speech": True,
                        "speech_ratio": speech_ratio,
                        "status": "forwarded_to_inference"
                    })
                else:
                    await send_json({
                        "type": "chunk_filtered",
                        "chunk_id": chunk["chunk_id"],
                        "session_id": session_id,
                        "start_ms": chunk["start_ms"],
                        "end_ms": chunk["end_ms"],
                        "is_speech": False,
                        "speech_ratio": speech_ratio,
                        "reason": "silence_vad"
                    })

    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected: session_id='{session_id}'")
    except Exception as e:
        logger.error(f"Error in WebSocket streaming loop [session_id='{session_id}']: {e}")
    finally:
        await worker.stop()
        buffer.clear()
        # Persist final session statistics (fire-and-forget — does not block cleanup)
        asyncio.create_task(_persist_session_close(
            session_id=session_id,
            bytes_received=session.bytes_received,
            chunks_produced=session.chunks_produced,
            speech_chunks=session.speech_chunks,
            dropped_chunks=session.dropped_chunks,
        ))
        session_manager.remove_session(session_id)
