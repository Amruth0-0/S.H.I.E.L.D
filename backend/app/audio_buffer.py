
class RollingAudioBuffer:
    """
    Rolling PCM byte buffer that accumulates incoming audio frames until the
    AudioChunker cuts them into windows.

    Chunks are processed inline as they are cut, so there is no chunk queue
    here; dropped audio is counted where it is detected — seq gaps in
    ``AudioChunker.dropped_frames``.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._raw_buffer: bytearray = bytearray()
        self.total_bytes_appended: int = 0

    def append(self, pcm_bytes: bytes) -> None:
        """Appends raw PCM audio bytes to the buffer."""
        self._raw_buffer.extend(pcm_bytes)
        self.total_bytes_appended += len(pcm_bytes)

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
