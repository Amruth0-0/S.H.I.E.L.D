from typing import List, Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Insecure placeholder secrets. The app refuses to start with these unless DEBUG=true.
DEFAULT_AUTH_SECRET_TOKEN = "shield_secret"
DEFAULT_JWT_SECRET_KEY = "shield_jwt_secret_key_change_in_production"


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
    # Development mode. Permits the insecure default secrets below; never enable in production.
    DEBUG: bool = False
    # Explicit allow-list (JSON list in .env). "*" is rejected because credentials are allowed.
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "tauri://localhost",
        "http://tauri.localhost",
    ]

    # Authentication & JWT
    AUTH_SECRET_TOKEN: str = DEFAULT_AUTH_SECRET_TOKEN
    # Dev-only: accept AUTH_SECRET_TOKEN on /ws/audio instead of a JWT. Requires DEBUG=true.
    ALLOW_STATIC_WS_TOKEN: bool = False
    JWT_SECRET_KEY: str = DEFAULT_JWT_SECRET_KEY
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Login brute-force protection (per username and per client IP)
    LOGIN_MAX_FAILED_ATTEMPTS: int = 5
    LOGIN_ATTEMPT_WINDOW_SECONDS: int = 300
    LOGIN_LOCKOUT_SECONDS: int = 300

    # Request size limits
    MAX_REQUEST_BODY_BYTES: int = 2 * 1024 * 1024   # Content-Length cap for HTTP requests
    MAX_AUDIO_SECONDS: float = 30.0                 # per decoded audio field on /moderation/audio
    MAX_WS_FRAME_BYTES: int = 64 * 1024             # per binary PCM frame on /ws/audio (~2 s)
    MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024        # body cap for POST /sessions/{id}/analyze
    MAX_UPLOAD_AUDIO_SECONDS: float = 120.0         # decoded audio cap for the same route

    # Database Persistence
    DATABASE_URL: str = "sqlite+aiosqlite:///./shield.db"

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

    # Voice Activity Detection (VAD, services/vad.py; decisions.md D21)
    # "auto" = WebRTC VAD when webrtcvad is installed, else the energy fallback
    # (logged as a WARNING at startup); "energy" forces the fallback.
    VAD_ENGINE: Literal["auto", "energy"] = "auto"
    # WebRTC aggressiveness, 0 (quality) to 3 (very aggressive). 0 keeps 96% of
    # validation speech chunks at -18 dB input against 83% for 3 (D21).
    VAD_MODE: int = 0
    VAD_SILENCE_THRESHOLD: float = 0.1  # Min ratio of speech frames to consider non-silent
    # Energy fallback: a chunk is speech when its RMS (full scale = 1.0) reaches
    # VAD_ENERGY_THRESHOLD. With VAD_ENERGY_ADAPTIVE the threshold follows the
    # session's noise floor (VAD_ENERGY_FLOOR_RATIO × a low percentile of recent
    # chunk RMS), clamped to [VAD_ENERGY_MIN_RMS, VAD_ENERGY_THRESHOLD]: it can
    # only get more sensitive than the fixed check, never less.
    VAD_ENERGY_THRESHOLD: float = 0.015
    VAD_ENERGY_ADAPTIVE: bool = True
    VAD_ENERGY_MIN_RMS: float = 0.003
    VAD_ENERGY_FLOOR_RATIO: float = 2.0

    # ── Moderation Pipeline ────────────────────────────────────────────────────
    # "real" loads SER v2 / Whisper / toxicity models; "mock" uses deterministic
    # mocks and must be opted into explicitly (tests, frontend development).
    PIPELINE_MODE: Literal["real", "mock"] = "real"
    # SER trigger for mock SER: minimum emotion confidence to forward audio to ASR
    PIPELINE_SER_TRIGGER_THRESHOLD: float = 0.60
    # SER head. "binary" (default since D24): two-class aggression gate, also
    # trained on CREMA-D (ser_w2v_binary_full_int8.onnx); it runs at the threshold
    # and window in its metadata (0.85, 1.0 s) unless PIPELINE_SER_AGGRESSION_THRESHOLD
    # / PIPELINE_SER_WINDOW_SECONDS are set explicitly. "whole": the 7-emotion head
    # trained on whole clips (ser_w2v_full_int8.onnx, D14/D15). "short": also trained
    # on 0.5–1 s crops; fires on most calm live-test speech (decisions.md D17).
    PIPELINE_SER_MODEL: Literal["whole", "short", "binary"] = "binary"
    # SER trigger for the real model: P(angry|disgust|fearful) needed to forward
    # audio to ASR. None = anger_threshold from the model's metadata (tuned on
    # whole clips). With PIPELINE_SER_WINDOW_SECONDS = 1.5, 0.50 and 0.60 are the
    # two validation-backed values for the 7-emotion heads (decisions.md D14); 0.50
    # is their default since the operating-point study (D15). The "binary" head
    # ignores this default and uses its own (D24). Change window and threshold together.
    PIPELINE_SER_AGGRESSION_THRESHOLD: Optional[float] = 0.50
    # Calibrated temperature condition from the model's metadata ("clean" | "degraded").
    # anger_threshold was tuned at "degraded" (T=1.0) and the live path cannot
    # tell clean from degraded audio, so only change this together with
    # PIPELINE_SER_AGGRESSION_THRESHOLD.
    PIPELINE_SER_TEMPERATURE: str = "degraded"
    # Audio SER scores for each live chunk: the last N seconds ending at the
    # chunk's end (taken from the job's rolling window), never less than the
    # 0.5 s chunk itself.  Longer windows see more of the utterance; they look
    # back, so they add SER compute but no decision delay. 1.5 s is the 7-emotion
    # heads' window (D14); the "binary" head uses 1.0 s from its metadata unless
    # this is set explicitly (D24). The worker keeps at least this much context.
    PIPELINE_SER_WINDOW_SECONDS: float = 1.5
    # Toxicity: the binary classifier's P(toxic) is labelled "toxic" at/above
    # PIPELINE_TOXICITY_THRESHOLD, "offensive" at/above PIPELINE_OFFENSIVE_THRESHOLD,
    # "safe" otherwise.
    PIPELINE_TOXICITY_THRESHOLD: float = 0.70
    # Toxicity model: "spoken" (fine-tuned on MuTox natural speech, default),
    # "spoken_v2" (recall-oriented re-train, D18: lower identity bias, fewer insults
    # caught than "spoken", fails the D15 rule), "jigsaw" (the original
    # Jigsaw-only release) or "phase2" (the multi-source written-text rebuild, Issue #27 §3;
    # high recall but fails the D15 false-positive cap and the identity-bias gate,
    # decisions.md D20). See shield_models/exported/model_card.md.
    PIPELINE_TOXICITY_MODEL: Literal["spoken", "spoken_v2", "jigsaw", "phase2"] = "spoken"
    PIPELINE_OFFENSIVE_THRESHOLD: float = 0.50
    # Decision engine fusion bands for non-safe labels (see pipeline/decision_engine.py):
    # toxic-tier label → mute at/above MUTE, mask at/above MASK, warn below;
    # offensive label  → mask at/above MASK, warn below.
    PIPELINE_FUSION_MUTE_THRESHOLD: float = 0.70
    PIPELINE_FUSION_MASK_THRESHOLD: float = 0.55
    # Toxicity-first rule (D16): a "toxic" label (P >= PIPELINE_TOXICITY_THRESHOLD)
    # is masked at least, whatever the emotion; mute still needs the fusion band.
    # "offensive" stays on the fusion bands.
    PIPELINE_TOXIC_MASK_IGNORES_EMOTION: bool = False
    # Optional calibrated thresholds.json (shield_models/pipeline/thresholds.py).
    # When set and present, its fusion_theta replaces PIPELINE_FUSION_MUTE_THRESHOLD.
    PIPELINE_THRESHOLDS_FILE: Optional[str] = None
    # Rolling context window sent to Whisper when SER triggers (seconds)
    PIPELINE_ASR_WINDOW_SECONDS: float = 4.0
    # Level normalization of the audio sent to Whisper (utils/audio_level.py,
    # D21): quiet utterances are raised towards PIPELINE_INPUT_TARGET_DBFS, by at
    # most PIPELINE_INPUT_MAX_GAIN_DB and never past -1 dBFS peak. Never
    # attenuates. Off by default: on validation it raised Whisper's WER at every
    # input level (D21). SER normalises its waveform itself and gets raw audio.
    PIPELINE_INPUT_NORMALIZE: bool = False
    PIPELINE_INPUT_TARGET_DBFS: float = -20.0
    PIPELINE_INPUT_MAX_GAIN_DB: float = 20.0
    # Hard timeouts for each inference stage
    PIPELINE_SER_TIMEOUT_SECONDS: float = 1.0
    PIPELINE_ASR_TIMEOUT_SECONDS: float = 5.0
    PIPELINE_TOXICITY_TIMEOUT_SECONDS: float = 2.0

    # Fusion score weights  (must sum to 1.0)
    PIPELINE_EMOTION_WEIGHT: float = 0.40
    PIPELINE_TOXICITY_WEIGHT: float = 0.60

    # ASR engine (pipeline/asr_service.py): "faster" = faster-whisper on
    # CTranslate2 (FasterWhisperASRService, FASTER_WHISPER_MODEL, default —
    # lower WER and latency than openai-whisper tiny, see D13); "openai" =
    # openai-whisper (WhisperASRService, WHISPER_MODEL_SIZE).
    ASR_ENGINE: Literal["openai", "faster"] = "faster"
    # Whisper model size: tiny | base | small | medium | large
    WHISPER_MODEL_SIZE: str = "tiny"
    # faster-whisper model (Systran/faster-whisper-<name>): tiny.en | base.en | …
    # base.en since D26 (3 s buffer); set "tiny.en" for the faster D13 model.
    FASTER_WHISPER_MODEL: str = "base.en"
    # CTranslate2 quantisation for faster-whisper on CPU.
    FASTER_WHISPER_COMPUTE_TYPE: str = "int8"
    # CTranslate2 threads per faster-whisper call; 0 = library default (4).
    ASR_CPU_THREADS: int = Field(default=0, ge=0)
    # Local model cache filled by scripts/fetch_models.sh (Whisper weights +
    # toxicity tokenizer). None = $SHIELD_MODELS_CACHE_DIR or <repo>/models_cache;
    # relative paths are resolved against the repository root. Models missing
    # from the cache are downloaded on first use as before.
    SHIELD_MODELS_CACHE_DIR: Optional[str] = None

    # ── Privacy ───────────────────────────────────────────────────────────────
    # Transcript text is never logged at INFO (only its length and a short hash).
    # True additionally logs the text at DEBUG level — local debugging only.
    LOG_TRANSCRIPTS: bool = False
    # Blank stored transcripts (decisions + their audit entries) older than
    # this many days, at startup and via models.retention.purge_expired_transcripts.
    # None (default) keeps transcripts until their session is deleted.
    TRANSCRIPT_RETENTION_DAYS: Optional[int] = Field(default=None, ge=1)
    # Clean transcripts of untriggered utterances (calm-speech fallback /
    # live transcript mode, D22) are shown live in the ``transcript`` message
    # but not stored.  True also stores them as ``allow`` decisions.
    PERSIST_CLEAN_TRANSCRIPTS: bool = False

    # ── Live inference scheduling (per WebSocket session) ─────────────────────
    # Bounded queue between the receive loop and the inference worker; when
    # full the oldest pending chunk is dropped.
    PIPELINE_INFERENCE_QUEUE_SIZE: int = 8
    # Chunks waiting longer than this are dropped instead of processed.
    PIPELINE_STALE_CHUNK_SECONDS: float = 2.0
    # Legacy "debounce" segmentation: only transcribe once at least this much audio has arrived
    # since the end of the previous ASR window (windows never overlap).
    PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS: float = 1.0
    # How live ASR windows are cut (services/inference_worker.py):
    #   "utterance" — one Whisper call per SER-triggered utterance, closed by
    #                 VAD silence or the max length below (default);
    #   "debounce"  — fixed non-overlapping windows of >= MIN_NEW_AUDIO (legacy,
    #                 kept for A/B evaluation).
    PIPELINE_ASR_SEGMENTATION: str = "utterance"
    # Non-speech after the last speech chunk that closes an utterance.
    PIPELINE_UTTERANCE_END_SILENCE_SECONDS: float = 0.5
    # Longest audio sent to Whisper in one call; a longer utterance is cut here.
    PIPELINE_UTTERANCE_MAX_SECONDS: float = 4.0
    # After a max-length cut, the next window starts this far before the cut,
    # so a word straddling the cut is transcribed whole at least once.
    PIPELINE_UTTERANCE_OVERLAP_SECONDS: float = 0.5
    # Calm-speech ASR fallback (D16, D19; "utterance" segmentation only):
    # utterances in which no chunk triggered SER are transcribed too.
    #   "off"    — untriggered utterances never reach Whisper;
    #   "always" — every untriggered utterance is transcribed (evaluation);
    #   "idle"   — only when the session's queue is empty and no ASR call is in
    #              flight, so the fallback never delays a triggered decision
    #              (default since D19).
    PIPELINE_ASR_FALLBACK: Literal["off", "always", "idle"] = "idle"
    # Live transcript mode (D22): transcribe every utterance, whatever SER says,
    # so the Console's live transcript shows everything that was said.  Implies
    # PIPELINE_ASR_FALLBACK="always" (see ``asr_fallback_mode``).
    PIPELINE_TRANSCRIBE_ALL: bool = False
    # Streaming partial transcripts (D23): while an utterance is still open,
    # transcribe the audio so far and send an early decision if it is already
    # masked or muted, so more of a long insult is still in the delay buffer.
    #   "off"       — whole utterances only (default);
    #   "triggered" — utterances with an SER-triggered chunk;
    #   "all"       — also calm ones (needs the calm-speech fallback on).
    # A partial starts only when the session queue is empty and no ASR call is
    # in flight, but then holds the worker for a Whisper call (D23: on a loaded
    # laptop fewer decisions arrived in time).
    PIPELINE_PARTIAL_ASR: Literal["off", "triggered", "all"] = "off"
    # First partial once the open utterance holds this much audio …
    PIPELINE_PARTIAL_MIN_SECONDS: float = Field(default=1.5, gt=0)
    # … and the next only after this much new audio since the previous one.
    PIPELINE_PARTIAL_INTERVAL_SECONDS: float = Field(default=1.0, gt=0)
    # Hallucination guard (pipeline/asr_guard.py): Whisper output failing any
    # check is treated as an empty transcript (no toxicity call).  The first
    # two mirror Whisper's own decode-failure thresholds.
    PIPELINE_ASR_MAX_COMPRESSION_RATIO: float = 2.4
    PIPELINE_ASR_MIN_AVG_LOGPROB: float = -1.0
    PIPELINE_ASR_MAX_NO_SPEECH_PROB: float = 0.8
    # A word repeated this many times in a row ("H-H-H-H-H-H") is degenerate.
    PIPELINE_ASR_MAX_WORD_REPEATS: int = 5
    # Threads shared by all sessions for blocking model calls.
    PIPELINE_INFERENCE_THREADS: int = 2

    @property
    def asr_fallback_mode(self) -> str:
        """Calm-speech fallback in effect: ``always`` in live transcript mode (D22)."""
        return "always" if self.PIPELINE_TRANSCRIBE_ALL else self.PIPELINE_ASR_FALLBACK

    @property
    def max_audio_bytes(self) -> int:
        """Largest decoded PCM payload accepted by /moderation/audio."""
        return int(self.SAMPLE_RATE * self.MAX_AUDIO_SECONDS) * self.SAMPLE_WIDTH * self.CHANNELS

    @property
    def static_ws_token_enabled(self) -> bool:
        return self.DEBUG and self.ALLOW_STATIC_WS_TOKEN and bool(self.AUTH_SECRET_TOKEN)

    def security_problems(self) -> List[str]:
        """Return configuration problems that must block startup outside DEBUG mode."""
        problems: List[str] = []
        if "*" in self.CORS_ORIGINS:
            problems.append("CORS_ORIGINS must not contain '*' (credentials are allowed); list origins explicitly.")
        if self.DEBUG:
            return problems
        if self.JWT_SECRET_KEY == DEFAULT_JWT_SECRET_KEY or len(self.JWT_SECRET_KEY) < 32:
            problems.append("JWT_SECRET_KEY is the built-in default or shorter than 32 characters.")
        if self.AUTH_SECRET_TOKEN == DEFAULT_AUTH_SECRET_TOKEN:
            problems.append("AUTH_SECRET_TOKEN is the built-in default.")
        if self.ALLOW_STATIC_WS_TOKEN:
            problems.append("ALLOW_STATIC_WS_TOKEN is a development-only flag and requires DEBUG=true.")
        return problems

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
