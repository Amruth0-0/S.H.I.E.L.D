from typing import List, Dict, Any, Optional, Tuple
from collections import deque
from config.settings import settings
from services.audio_buffer import RollingAudioBuffer
from utils.logger import logger


class AudioChunker:
    """
    Extracts fixed-duration (500ms) overlapping (250ms) PCM audio chunks
    from a RollingAudioBuffer with precise timestamp tracking.

    Index contract
    ──────────────
    Every binary frame carries the shell's ``seq`` (uint32 LE header): the
    0-based index of that 250 ms chunk in the native shell's DelayBuffer.
    ``seq`` is never rewound by the shell, so it is an absolute index that
    survives WebSocket reconnects.  Each emitted window carries the
    *inclusive* range ``[start_chunk_idx, end_chunk_idx]`` of the seqs whose
    bytes it contains — a 500 ms window over frames ``s`` and ``s+1`` is
    ``(s, s+1)``.

    A seq gap (frames lost upstream, e.g. while the WS was down) drops the
    partially-buffered audio so no window ever straddles the gap, and the
    missing frames are counted in ``dropped_frames``.

    Without any seq headers (legacy callers) frames are assumed contiguous
    from seq 0, i.e. ``seq = byte_offset // step_bytes``.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.chunk_counter = 0
        self.processed_samples_offset = 0
        # Absolute byte offset (since session start) of buffer[0].
        self._origin = 0
        # (abs_start_byte, abs_end_byte, seq) for frames still in the buffer.
        self._frames: "deque[Tuple[int, int, int]]" = deque()
        self._expected_seq: Optional[int] = None
        # Shell frames that never arrived (seq gaps) — real drops.
        self.dropped_frames = 0

    def ingest(self, seq: int, pcm: bytes, buffer: RollingAudioBuffer) -> None:
        """Append one shell frame (``seq`` from the header) to ``buffer``."""
        if self._expected_seq is not None and seq != self._expected_seq:
            if seq > self._expected_seq:
                missing = seq - self._expected_seq
                self.dropped_frames += missing
                logger.warning(
                    f"[Chunker '{self.session_id}'] seq gap: expected {self._expected_seq}, "
                    f"got {seq} ({missing} frame(s) dropped upstream)"
                )
            else:
                logger.warning(
                    f"[Chunker '{self.session_id}'] seq went backwards "
                    f"({self._expected_seq} → {seq}); realigning"
                )
            self._discard_partial(buffer)

        start = self._origin + buffer.get_buffered_bytes_len()
        buffer.append(pcm)
        self._frames.append((start, start + len(pcm), seq))
        self._expected_seq = seq + 1

    def _discard_partial(self, buffer: RollingAudioBuffer) -> None:
        leftover = buffer.get_buffered_bytes_len()
        buffer.consume_bytes(leftover)
        self._origin += leftover
        self.processed_samples_offset += leftover // settings.bytes_per_sample
        self._frames.clear()

    def _seq_at(self, abs_byte: int) -> int:
        for start, end, seq in self._frames:
            if start <= abs_byte < end:
                return seq
        return abs_byte // settings.step_bytes

    def process_buffer(self, buffer: RollingAudioBuffer, *, include_tail: bool = False) -> List[Dict[str, Any]]:
        """
        Extract all complete windows. At the end of an upload, also emit an
        unpadded final window when it contains previously unanalyzed audio.
        """
        extracted_chunks: List[Dict[str, Any]] = []

        chunk_bytes = settings.chunk_bytes
        step_bytes = settings.step_bytes
        bytes_per_sample = settings.bytes_per_sample

        raw_data = buffer.read_buffer()

        while raw_data:
            window_bytes = min(len(raw_data), chunk_bytes)
            if window_bytes < chunk_bytes:
                overlap = chunk_bytes - step_bytes if self.chunk_counter else 0
                if not include_tail or window_bytes <= overlap:
                    break
            chunk_pcm = bytes(raw_data[:window_bytes])
            sample_count = window_bytes // bytes_per_sample

            start_ms = round((self.processed_samples_offset / settings.SAMPLE_RATE) * 1000, 2)
            end_ms = round(((self.processed_samples_offset + sample_count) / settings.SAMPLE_RATE) * 1000, 2)

            self.chunk_counter += 1

            start_chunk_idx = self._seq_at(self._origin)
            end_chunk_idx = self._seq_at(self._origin + window_bytes - 1)

            chunk_meta = {
                "chunk_id": f"{self.session_id}_{self.chunk_counter:06d}",
                "session_id": self.session_id,
                "pcm_data": chunk_pcm,
                "sample_rate": settings.SAMPLE_RATE,
                "sample_count": sample_count,
                "start_sample": self.processed_samples_offset,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "start_chunk_idx": start_chunk_idx,
                "end_chunk_idx": end_chunk_idx,
                "is_overlap": self.chunk_counter > 1,
            }

            extracted_chunks.append(chunk_meta)

            # Advance buffer by step_bytes (250ms step)
            advance_bytes = step_bytes if window_bytes == chunk_bytes else window_bytes
            buffer.consume_bytes(advance_bytes)
            self._origin += advance_bytes
            self.processed_samples_offset += advance_bytes // bytes_per_sample
            while self._frames and self._frames[0][1] <= self._origin:
                self._frames.popleft()

            # Re-read remaining raw_data
            raw_data = buffer.read_buffer()

        return extracted_chunks
