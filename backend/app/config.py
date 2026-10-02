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

    # Authentication & JWT
    AUTH_SECRET_TOKEN: str = os.getenv("AUTH_SECRET_TOKEN", "shield_secret")
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "shield_jwt_secret_key_change_in_production")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Database Persistence
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./shield.db")

    @property
    def async_database_url(self) -> str:
        url = self.DATABASE_URL
        if url.startswith("sqlite://") and not url.startswith("sqlite+aiosqlite://"):
            return url.replace("sqlite://", "sqlite+aiosqlite://", 1)
        if url.startswith("postgresql://") and not url.startswith("postgresql+asyncpg://"):
            return url.replace("postgresql://", "postgresql+asyncpg://", 1)
        if url.startswith("postgres://") and not url.startswith("postgresql+asyncpg://"):
            return url.replace("postgres://", "postgresql+asyncpg://", 1)
        return url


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

    # ── Moderation Pipeline ────────────────────────────────────────────────────
    # SER trigger: minimum emotion confidence to forward audio to ASR
    PIPELINE_SER_TRIGGER_THRESHOLD: float = 0.60
    # Toxicity: minimum confidence to apply a non-allow action
    PIPELINE_TOXICITY_THRESHOLD: float = 0.70
    # Rolling context window sent to Whisper when SER triggers (seconds)
    PIPELINE_ASR_WINDOW_SECONDS: float = 4.0
    # Hard timeouts for each inference stage
    PIPELINE_SER_TIMEOUT_SECONDS: float = 1.0
    PIPELINE_ASR_TIMEOUT_SECONDS: float = 5.0
    PIPELINE_TOXICITY_TIMEOUT_SECONDS: float = 2.0

    # Fusion score weights  (must sum to 1.0)
    PIPELINE_EMOTION_WEIGHT: float = 0.40
    PIPELINE_TOXICITY_WEIGHT: float = 0.60

    # Whisper model size: tiny | base | small | medium | large
    WHISPER_MODEL_SIZE: str = "tiny"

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
