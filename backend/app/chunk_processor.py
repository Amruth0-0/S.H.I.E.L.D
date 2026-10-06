from typing import List, Dict, Any
from app.config import settings
from app.audio_buffer import RollingAudioBuffer
from app.logger import logger


class AudioChunker:
    """
    Extracts fixed-duration (500ms) overlapping (250ms) PCM audio chunks
    from a RollingAudioBuffer with precise timestamp tracking and zero data loss.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.chunk_counter = 0
        self.processed_samples_offset = 0

    def process_buffer(self, buffer: RollingAudioBuffer) -> List[Dict[str, Any]]:
        """
        Extracts all ready chunks from the buffer and advances the buffer window by step_bytes.
        """
        extracted_chunks: List[Dict[str, Any]] = []

        chunk_bytes = settings.chunk_bytes
        step_bytes = settings.step_bytes
        bytes_per_sample = settings.bytes_per_sample

        raw_data = buffer.read_buffer()

        while len(raw_data) >= chunk_bytes:
            chunk_pcm = bytes(raw_data[:chunk_bytes])
            sample_count = chunk_bytes // bytes_per_sample

            start_ms = round((self.processed_samples_offset / settings.SAMPLE_RATE) * 1000, 2)
            end_ms = round(start_ms + settings.CHUNK_DURATION_MS, 2)

            self.chunk_counter += 1

            # Chunk indices are session-scoped; clamp defensively to >= 0 so an
            # early-session chunk can never produce a negative index.
            start_chunk_idx = max(0, 2 * (self.chunk_counter - 1))
            end_chunk_idx = start_chunk_idx + 1

            chunk_meta = {
                "chunk_id": f"{self.session_id}_{self.chunk_counter:06d}",
                "session_id": self.session_id,
                "pcm_data": chunk_pcm,
                "sample_rate": settings.SAMPLE_RATE,
                "sample_count": sample_count,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "start_chunk_idx": start_chunk_idx,
                "end_chunk_idx": end_chunk_idx,
                "is_overlap": self.chunk_counter > 1,
            }

            extracted_chunks.append(chunk_meta)
            buffer.enqueue_chunk(chunk_meta)

            # Advance buffer by step_bytes (250ms step)
            buffer.consume_bytes(step_bytes)
            self.processed_samples_offset += step_bytes // bytes_per_sample

            # Re-read remaining raw_data
            raw_data = buffer.read_buffer()

        return extracted_chunks
