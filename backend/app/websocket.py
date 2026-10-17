"""
app/websocket.py
────────────────
WebSocket endpoint for real-time PCM audio streaming.

Changes from Phase 1
────────────────────
- Session creation is persisted to the database via db/crud.create_session_record().
- Session close/stats are persisted to the database on disconnect.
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

Authentication & ownership
──────────────────────────
- /ws/audio/{session_id}?token=<JWT access token>. The legacy static
  AUTH_SECRET_TOKEN is accepted only when DEBUG and ALLOW_STATIC_WS_TOKEN are
  both enabled (dev-only); such sessions have no owner.
- Session ids should be issued by POST /sessions (owned by the caller). A
  client-chosen id is still accepted if unused, and becomes owned by the caller.
- A connection is rejected (policy violation, before accept) when the id is
  already live on another connection or its DB row belongs to another user.
- The session row is created/verified synchronously before accept so the
  ownership check cannot race.
- Binary frames larger than MAX_WS_FRAME_BYTES (close 1009) or with an odd
  byte length (not 16-bit PCM, close 1003) end the connection.
- /ws (generic control channel) requires the same token.

Disconnect cleanup
──────────────────
- On disconnect the worker is stopped (pending jobs discarded, an in-flight
  decision write completes) and the final stats are written, each in its own
  task waited on with a shielded, bounded wait.  A client disconnect can cancel
  the endpoint task, but never splits a DB transaction (no decision without its
  audit entry, no SQLite write lock left held) and never hangs the endpoint.
"""

import asyncio
import re
import struct
import time

import anyio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query, status
from typing import Optional
from app.config import settings
from app.logger import logger
from app.session_manager import session_manager
from app.audio_buffer import RollingAudioBuffer
from app.chunk_processor import AudioChunker
from app.inference_worker import InferenceJob, SessionInferenceWorker, asr_context_seconds
from app.vad import build_vad
from auth.jwt_handler import verify_websocket_token
from pipeline.decision_engine import ModerationDecision
from pipeline.factory import get_pipeline_runtime_async

# First 4 bytes of every webm/Matroska stream (EBML header ID).
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"

router = APIRouter()

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")
WS_1009_MESSAGE_TOO_BIG = 1009
# Upper bound on waiting for the final session-stats write during cleanup.
_SESSION_CLOSE_TIMEOUT_S = 10.0


@router.websocket("/ws")
async def generic_websocket_endpoint(websocket: WebSocket, token: Optional[str] = Query(None)):
    """
    Generic WebSocket endpoint for health / control signals on app mount.
    Once a session is created, the client reconnects to /ws/audio/{session_id}.
    """
    is_valid, _ = _validate_ws_token(token)
    if not is_valid:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized: Invalid token")
        return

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
    1. A valid JWT access token (normal path).
    2. The legacy static AUTH_SECRET_TOKEN — only when the dev-only
       ALLOW_STATIC_WS_TOKEN flag is enabled together with DEBUG.

    Returns (is_valid, jwt_claims_or_None).
    """
    claims = verify_websocket_token(token)
    if claims is not None:
        return True, claims

    if session_manager.validate_static_token(token):
        return True, None

    return False, None


async def _claim_session_record(session_id: str, user_id: Optional[int]) -> bool:
    """
    Create the DB row for session_id owned by user_id, or verify an existing
    row already belongs to user_id. Returns False if it belongs to someone else.
    Raises on DB errors so the caller fails closed.
    """
    from db.session import AsyncSessionLocal
    from db import crud as db_crud
    async with AsyncSessionLocal() as db:
        existing = await db_crud.get_session_record(db, session_id)
        if existing is not None:
            return existing.user_id == user_id
        await db_crud.create_session_record(db, session_id=session_id, user_id=user_id)
        await db_crud.create_audit_entry(
            db,
            event_type="session_created",
            session_id=session_id,
            payload={"session_id": session_id, "user_id": user_id},
        )
        await db.commit()
        return True


async def _persist_session_close(
    session_id: str,
    bytes_received: int,
    chunks_produced: int,
    speech_chunks: int,
    dropped_chunks: int,
) -> None:
    """Persist session final stats and audit log; failures are logged, not raised."""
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


async def _persist_decision(session_id: str, decision: ModerationDecision) -> Optional[int]:
    """Persist a moderation decision + audit entry and return the Decision row id.

    Failures are logged, not raised (returns None).
    """
    try:
        from db.session import AsyncSessionLocal
        from db import crud as db_crud
        async with AsyncSessionLocal() as db:
            if await db_crud.get_session_record(db, session_id) is None:
                await db_crud.create_session_record(db, session_id=session_id)
            decision_row, _ = await db_crud.persist_moderation_event(db, decision)
            await db.commit()
            return decision_row.id
    except Exception as exc:
        logger.error(f"[WS] Failed to persist decision for '{session_id}': {exc}")
        return None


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
    # 1. Validate Authentication Token (JWT, or static secret in dev-only mode)
    is_valid, jwt_claims = _validate_ws_token(token)
    if not is_valid:
        logger.warning(f"Rejecting unauthorized WebSocket connection for session_id: {session_id}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized: Invalid token")
        return

    if not _SESSION_ID_RE.match(session_id):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Invalid session_id")
        return

    user_id: Optional[int] = None
    if jwt_claims is not None:
        try:
            user_id = int(jwt_claims["sub"])
        except (KeyError, ValueError, TypeError):
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized: Invalid token")
            return

    # 2. Claim the live session in memory (synchronous, so no two connections can win)
    session = session_manager.create_session(session_id, user_id=user_id)
    if not session:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Session already active")
        return

    # 3. Create or verify ownership of the persisted session row before accepting
    try:
        owned = await _claim_session_record(session_id, user_id)
    except Exception as exc:
        logger.error(f"[WS] Could not verify session record for '{session_id}': {exc}")
        session_manager.remove_session(session_id, session)
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR, reason="Session store unavailable")
        return
    if not owned:
        logger.warning(f"[WS] Rejecting user_id={user_id}: session '{session_id}' belongs to another user")
        session_manager.remove_session(session_id, session)
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Session belongs to another user")
        return

    await websocket.accept()

    # 4. Fail closed: never accept audio we cannot moderate.
    runtime = await get_pipeline_runtime_async()
    if not runtime.ready:
        logger.error(f"[WS] Rejecting session '{session_id}': pipeline not ready — {runtime.failure_summary()}")
        session_manager.remove_session(session_id, session)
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

    asr_window_seconds = asr_context_seconds()
    buffer = RollingAudioBuffer(session_id=session_id, history_seconds=asr_window_seconds)
    chunker = AudioChunker(session_id=session_id)
    vad = build_vad()  # per session: WebRTC's noise model and the energy floor are stream state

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

    async def persist(decision: ModerationDecision) -> Optional[int]:
        # The session row was claimed synchronously before accept().
        return await _persist_decision(session_id, decision)

    asr_window_bytes = int(asr_window_seconds * settings.SAMPLE_RATE) * settings.bytes_per_sample
    worker = SessionInferenceWorker(
        session_id=session_id,
        pipeline=runtime.pipeline,
        send=send_from_worker,
        persist=persist,
        count=lambda name: session_manager.increment(session, name),
        queue_size=settings.PIPELINE_INFERENCE_QUEUE_SIZE,
        stale_after_s=settings.PIPELINE_STALE_CHUNK_SECONDS,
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

            if len(data) > settings.MAX_WS_FRAME_BYTES:
                logger.warning(f"[WS] Frame of {len(data)} bytes exceeds limit [session_id='{session_id}']")
                await websocket.close(code=WS_1009_MESSAGE_TOO_BIG, reason="Frame too large")
                break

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
                # Not whole 16-bit samples: a broken client, not recoverable.
                logger.warning(
                    f"[WS] Frame payload of {len(data) - 4} B is not whole i16 "
                    f"samples [session_id='{session_id}'] — closing"
                )
                await websocket.close(
                    code=status.WS_1003_UNSUPPORTED_DATA,
                    reason="PCM frames must be 16-bit aligned",
                )
                break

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
                is_speech, speech_ratio = vad.is_speech_chunk(chunk["pcm_data"])
                end_byte = (chunk["start_sample"] + chunk["sample_count"]) * settings.bytes_per_sample

                if is_speech:
                    session_manager.increment(session, "speech_chunks")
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
                    # Lets the utterance segmenter close a window on silence.
                    worker.submit_silence(InferenceJob(
                        chunk_id=chunk["chunk_id"],
                        chunk_index=session.chunks_produced - 1,
                        pcm=b"",
                        start_ms=chunk["start_ms"],
                        end_ms=chunk["end_ms"],
                        end_byte=end_byte,
                        window=b"",
                        window_start_byte=end_byte,
                        enqueued_at=time.monotonic(),
                        start_chunk_idx=chunk["start_chunk_idx"],
                        end_chunk_idx=chunk["end_chunk_idx"],
                        is_speech=False,
                    ))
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
        # A disconnect may cancel this task (repeatedly, under anyio), so every
        # DB write below runs in its own task and is waited on shielded and
        # bounded: cancellation never splits a transaction, and never hangs here.
        try:
            await worker.stop()
            buffer.clear()
            close_task = asyncio.ensure_future(_persist_session_close(
                session_id=session_id,
                bytes_received=session.bytes_received,
                chunks_produced=session.chunks_produced,
                speech_chunks=session.speech_chunks,
                dropped_chunks=session.dropped_chunks,
            ))
            with anyio.CancelScope(shield=True):
                await asyncio.wait({close_task}, timeout=_SESSION_CLOSE_TIMEOUT_S)
        finally:
            session_manager.remove_session(session_id, session)
