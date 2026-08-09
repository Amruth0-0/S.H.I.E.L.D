import os
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """S.H.I.E.L.D. Backend Configuration Settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Server Settings
    PROJECT_NAME: str = "S.H.I.E.L.D. Backend"
    VERSION: str = "0.1.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: List[str] = ["*"]

    # Authentication
    AUTH_SECRET_TOKEN: str = os.getenv("AUTH_SECRET_TOKEN", "shield_secret")

    # Audio Contract Specifications
    SAMPLE_RATE: int = 16000  # 16 kHz
    CHANNELS: int = 1         # Mono
    SAMPLE_WIDTH: int = 2     # 16-bit PCM (2 bytes per sample)

    # Audio Chunking Specifications
    CHUNK_DURATION_MS: int = 500  # 500 ms window
    CHUNK_OVERLAP_MS: int = 250   # 250 ms overlap

    # Voice Activity Detection (VAD)
    VAD_MODE: int = 3             # 0 (quality) to 3 (very aggressive)
    VAD_SILENCE_THRESHOLD: float = 0.1  # Min ratio of speech frames to consider non-silent

    # Backpressure Management
    MAX_BUFFER_CHUNKS: int = 50   # Max chunks in queue before dropping oldest chunk

    @property
    def bytes_per_sample(self) -> int:
        return self.SAMPLE_WIDTH * self.CHANNELS

    @property
    def chunk_bytes(self) -> int:
        """Total byte size of a 500ms chunk (16000 * 0.5 * 2 = 16,000 bytes)."""
        return int((self.SAMPLE_RATE * self.CHUNK_DURATION_MS / 1000) * self.bytes_per_sample)

    @property
    def overlap_bytes(self) -> int:
        """Byte overlap length (16000 * 0.25 * 2 = 8,000 bytes)."""
        return int((self.SAMPLE_RATE * self.CHUNK_OVERLAP_MS / 1000) * self.bytes_per_sample)

    @property
    def step_bytes(self) -> int:
        """Byte step forward per chunk (chunk_bytes - overlap_bytes = 8,000 bytes)."""
        return self.chunk_bytes - self.overlap_bytes


settings = Settings()
