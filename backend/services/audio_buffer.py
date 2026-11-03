from typing import Tuple

from config.settings import settings


class RollingAudioBuffer:
    """
    Rolling PCM byte buffer that accumulates incoming audio frames until the
    AudioChunker cuts them into windows.

    It also retains the last ``history_seconds`` of audio so the ASR stage can
    read a rolling context window.  There is no chunk queue here: queueing and
    drop-stale backpressure live in ``services.inference_worker``, and lost shell
    frames are counted as seq gaps in ``AudioChunker.dropped_frames``.
    """

    def __init__(
        self,
        session_id: str,
        history_seconds: float = settings.PIPELINE_ASR_WINDOW_SECONDS,
    ):
        self.session_id = session_id
        self._raw_buffer: bytearray = bytearray()
        self.total_bytes_appended: int = 0

        # Recent audio retained for the ASR context window.  Kept separately
        # from _raw_buffer, which the chunker consumes.  Byte offsets are
        # absolute since session start (_history[0] == byte _history_start).
        self._history: bytearray = bytearray()
        self._history_start: int = 0
        self._history_keep_bytes: int = (
            int(history_seconds * settings.SAMPLE_RATE) * settings.bytes_per_sample
            + settings.chunk_bytes
        )

    def append(self, pcm_bytes: bytes) -> None:
        """Appends raw PCM audio bytes to the buffer."""
        self._raw_buffer.extend(pcm_bytes)
        self.total_bytes_appended += len(pcm_bytes)

        # Trim *before* extending so every chunk extracted from this frame can
        # still see a full history window ending at its own end offset.
        excess = len(self._history) - self._history_keep_bytes
        if excess > 0:
            del self._history[:excess]
            self._history_start += excess
        self._history.extend(pcm_bytes)

    def recent_audio(self, end_byte: int, max_bytes: int) -> Tuple[bytes, int]:
        """Return up to ``max_bytes`` of audio ending at absolute ``end_byte``.

        Returns:
            (pcm_bytes, start_byte) — start_byte is the absolute offset of the
            first returned byte (clamped to what is still retained).
        """
        history_end = self._history_start + len(self._history)
        end_byte = min(end_byte, history_end)
        start_byte = max(end_byte - max_bytes, self._history_start)
        if start_byte >= end_byte:
            return b"", end_byte
        lo = start_byte - self._history_start
        return bytes(self._history[lo:end_byte - self._history_start]), start_byte

    def get_buffered_bytes_len(self) -> int:
        return len(self._raw_buffer)

    def read_buffer(self) -> bytearray:
        return self._raw_buffer

    def consume_bytes(self, num_bytes: int) -> None:
        """Removes num_bytes from the front of the rolling buffer."""
        if num_bytes > 0:
            del self._raw_buffer[:num_bytes]

    def clear(self) -> None:
        """Clears the raw buffer."""
        self._raw_buffer.clear()
        self._history.clear()
