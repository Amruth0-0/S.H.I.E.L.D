from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query, status
from typing import Optional
from app.config import settings
from app.logger import logger
from app.session_manager import session_manager
from app.audio_buffer import RollingAudioBuffer
from app.chunk_processor import AudioChunker
from app.vad import vad_detector

try:
    from shield_models.inference.toxicity_inference import ToxicityInference
    toxicity_model = ToxicityInference()
except Exception as _e:
    logger.warning(f"Could not load ToxicityInference module: {_e}")
    toxicity_model = None

router = APIRouter()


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
    # 1. Validate Authentication Token
    if not session_manager.validate_token(token):
        logger.warning(f"Rejecting unauthorized WebSocket connection for session_id: {session_id}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized: Invalid token")
        return

    await websocket.accept()

    # 2. Register Session
    session = session_manager.create_session(session_id, token)
    if not session:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Session creation failed")
        return

    buffer = RollingAudioBuffer(session_id=session_id)
    chunker = AudioChunker(session_id=session_id)

    logger.info(f"WebSocket client connected: session_id='{session_id}'")

    try:
        # Initial Connection Acknowledgment
        await websocket.send_json({
            "type": "connection_established",
            "session_id": session_id,
            "sample_rate": settings.SAMPLE_RATE,
            "chunk_duration_ms": settings.CHUNK_DURATION_MS,
            "overlap_ms": settings.CHUNK_OVERLAP_MS
        })

        while True:
            # 3. Receive binary PCM audio payload
            data = await websocket.receive_bytes()
            if not data:
                continue

            # Update session metrics
            session.bytes_received += len(data)

            # 4. Append to Rolling Buffer
            buffer.append(data)

            # 5. Extract fixed 500ms / 250ms overlap chunks
            new_chunks = chunker.process_buffer(buffer)

            for chunk in new_chunks:
                session.chunks_produced += 1

                # 6. Apply Voice Activity Detection (VAD)
                is_speech, speech_ratio = vad_detector.is_speech_chunk(chunk["pcm_data"])

                if is_speech:
                    session.speech_chunks += 1
                    tox_result = None
                    if toxicity_model is not None:
                        # Example placeholder text scoring when audio snippet is ready for toxicity analysis
                        tox_result = toxicity_model.predict("Sample speech snippet")

                    # Send confirmation & metadata for non-silent chunk ready for ML inference
                    payload = {
                        "type": "chunk_processed",
                        "chunk_id": chunk["chunk_id"],
                        "session_id": session_id,
                        "start_ms": chunk["start_ms"],
                        "end_ms": chunk["end_ms"],
                        "is_speech": True,
                        "speech_ratio": speech_ratio,
                        "status": "forwarded_to_inference"
                    }
                    if tox_result is not None:
                        payload["toxicity"] = tox_result

                    await websocket.send_json(payload)
                else:
                    await websocket.send_json({
                        "type": "chunk_filtered",
                        "chunk_id": chunk["chunk_id"],
                        "session_id": session_id,
                        "start_ms": chunk["start_ms"],
                        "end_ms": chunk["end_ms"],
                        "is_speech": False,
                        "speech_ratio": speech_ratio,
                        "reason": "silence_vad"
                    })

            # Check for buffer backpressure drops
            if buffer.dropped_chunks_count > session.dropped_chunks:
                session.dropped_chunks = buffer.dropped_chunks_count

    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected: session_id='{session_id}'")
    except Exception as e:
        logger.error(f"Error in WebSocket streaming loop [session_id='{session_id}']: {e}")
    finally:
        buffer.clear()
        session_manager.remove_session(session_id)
