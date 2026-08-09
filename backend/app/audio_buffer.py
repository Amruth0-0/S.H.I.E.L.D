import collections
from typing import List, Optional, Tuple
from app.config import settings
from app.logger import logger


class RollingAudioBuffer:
    """
    Rolling PCM byte buffer that accumulates incoming audio frames and
    manages a bounded queue of chunks for downstream processing with backpressure handling.
    """

    def __init__(self, session_id: str, max_chunks: int = settings.MAX_BUFFER_CHUNKS):
        self.session_id = session_id
        self.max_chunks = max_chunks
        self._raw_buffer: bytearray = bytearray()
        self._queue: collections.deque = collections.deque(maxlen=self.max_chunks)
        self.total_bytes_appended: int = 0
        self.dropped_chunks_count: int = 0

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

    def enqueue_chunk(self, chunk: dict) -> bool:
        """
        Enqueues a processed audio chunk.
        If the queue reaches maxlen, the oldest chunk is dropped (backpressure handling),
        and a warning is logged.
        """
        if len(self._queue) >= self.max_chunks:
            dropped = self._queue.popleft()
            self.dropped_chunks_count += 1
            logger.warning(
                f"Backpressure warning [Session '{self.session_id}']: Queue full ({self.max_chunks} chunks). "
                f"Dropped oldest chunk_id '{dropped.get('chunk_id')}'."
            )

        self._queue.append(chunk)
        return True

    def pop_chunk(self) -> Optional[dict]:
        """Pops the next available chunk for downstream processing."""
        if self._queue:
            return self._queue.popleft()
        return None

    def clear(self) -> None:
        """Clears raw buffer and chunk queue."""
        self._raw_buffer.clear()
        self._queue.clear()
