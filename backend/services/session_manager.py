import asyncio
import hmac
import time
import uuid
from typing import Dict, List, Optional
import anyio
from pydantic import BaseModel, Field, PrivateAttr
from config.settings import settings
from utils.logger import logger


LIFETIME_COUNTERS = (
    "speech_chunks",
    "ser_invocations",
    "asr_invocations",
    "asr_debounced",
    "asr_fallback_invocations",
    "asr_fallback_skipped",
    "utterances",
    "transcripts_emitted",
    "asr_partial_invocations",
    "asr_partial_skipped",
    "partial_decisions_emitted",
    "inference_dropped_overflow",
    "inference_dropped_stale",
    "decisions_emitted",
)


class SessionStats(BaseModel):
    session_id: str
    user_id: Optional[int] = None
    created_at: float = Field(default_factory=time.time)
    bytes_received: int = 0
    chunks_produced: int = 0
    speech_chunks: int = 0
    dropped_chunks: int = 0
    is_active: bool = True
    _receive_scope: Optional[anyio.CancelScope] = PrivateAttr(default=None)
    _closed: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    # Live inference counters (see services/inference_worker.py)
    ser_invocations: int = 0
    asr_invocations: int = 0
    asr_debounced: int = 0
    # Calm-speech ASR fallback (D16): untriggered utterances transcribed
    # (included in asr_invocations) and refused in idle mode.
    asr_fallback_invocations: int = 0
    asr_fallback_skipped: int = 0
    # Live transcript (D22): ASR windows the segmenter closed (admitted or not)
    # and ``transcript`` messages sent; their ratio is the transcript coverage.
    utterances: int = 0
    transcripts_emitted: int = 0
    # Streaming partials (D23): partial ASR calls (included in asr_invocations),
    # partials refused because the worker was busy, early mask/mute decisions.
    asr_partial_invocations: int = 0
    asr_partial_skipped: int = 0
    partial_decisions_emitted: int = 0
    inference_dropped_overflow: int = 0
    inference_dropped_stale: int = 0
    decisions_emitted: int = 0

    def receive_scope(self) -> anyio.CancelScope:
        """Cancel socket handling when the REST endpoint stops this session."""
        self._receive_scope = anyio.CancelScope()
        if not self.is_active:
            self._receive_scope.cancel()
        return self._receive_scope

    async def end(self) -> None:
        self.is_active = False
        if self._receive_scope is not None:
            self._receive_scope.cancel()
        await self._closed.wait()

    def mark_closed(self) -> None:
        self.is_active = False
        self._receive_scope = None
        self._closed.set()

    @property
    def duration_seconds(self) -> float:
        return round(time.time() - self.created_at, 2)


class SessionManager:
    """
    Tracks live streaming sessions and their statistics.

    Authentication happens before a session is created (see controllers/websocket.py);
    this class only enforces that a session_id is live on one connection at a time.
    """

    def __init__(self):
        self._sessions: Dict[str, SessionStats] = {}
        # Cumulative counters across all sessions (survive session removal) so
        # SER-gating compute savings can be measured: compare speech_chunks
        # (chunks that would have been transcribed without gating) with
        # asr_invocations.
        self._lifetime: Dict[str, int] = {name: 0 for name in LIFETIME_COUNTERS}

    def increment(self, session: SessionStats, counter: str, amount: int = 1) -> None:
        """Increment a per-session counter and its lifetime total."""
        setattr(session, counter, getattr(session, counter) + amount)
        self._lifetime[counter] += amount

    @staticmethod
    def new_session_id() -> str:
        """Server-issued, unguessable session identifier."""
        return f"session_{uuid.uuid4().hex}"

    @staticmethod
    def validate_static_token(token: Optional[str]) -> bool:
        """Dev-only: match the shared AUTH_SECRET_TOKEN (requires DEBUG + ALLOW_STATIC_WS_TOKEN)."""
        if not settings.static_ws_token_enabled or not token:
            return False
        return hmac.compare_digest(token.encode(), settings.AUTH_SECRET_TOKEN.encode())

    def create_session(self, session_id: str, user_id: Optional[int] = None) -> Optional[SessionStats]:
        """
        Register a live session. Returns None if session_id is already live, so a
        second connection can never hijack or reset another connection's stats.
        """
        if session_id in self._sessions:
            logger.warning(f"Rejected duplicate live session_id '{session_id}'")
            return None

        session = SessionStats(session_id=session_id, user_id=user_id)
        self._sessions[session_id] = session
        logger.info(f"Streaming session created: {session_id} (user_id={user_id})")
        return session

    def get_session(self, session_id: str) -> Optional[SessionStats]:
        return self._sessions.get(session_id)

    def remove_session(self, session_id: str, session: Optional[SessionStats] = None) -> None:
        """Remove a live session. When `session` is given, only remove that exact instance."""
        current = self._sessions.get(session_id)
        if current is None or (session is not None and current is not session):
            return
        current.mark_closed()
        logger.info(f"Session ended and cleaned up: {session_id} (Stats: {current.model_dump()})")
        del self._sessions[session_id]

    def get_active_sessions(self, user_id: Optional[int] = None) -> List[dict]:
        """List live sessions; when user_id is given, only that user's sessions."""
        return [
            {
                "session_id": s.session_id,
                "user_id": s.user_id,
                "duration_seconds": s.duration_seconds,
                "bytes_received": s.bytes_received,
                "chunks_produced": s.chunks_produced,
                "speech_chunks": s.speech_chunks,
                "dropped_chunks": s.dropped_chunks,
                "is_active": s.is_active,
                **{name: getattr(s, name) for name in LIFETIME_COUNTERS if name != "speech_chunks"},
            }
            for s in self._sessions.values()
            if user_id is None or s.user_id == user_id
        ]

    def get_metrics(self) -> dict:
        total_sessions = len(self._sessions)
        total_bytes = sum(s.bytes_received for s in self._sessions.values())
        total_chunks = sum(s.chunks_produced for s in self._sessions.values())
        total_speech = sum(s.speech_chunks for s in self._sessions.values())
        total_dropped = sum(s.dropped_chunks for s in self._sessions.values())

        return {
            "active_sessions_count": total_sessions,
            "total_bytes_received": total_bytes,
            "total_chunks_produced": total_chunks,
            "total_speech_chunks": total_speech,
            "total_dropped_chunks": total_dropped,
            "pipeline_counters": self.get_pipeline_counters(),
        }

    def get_pipeline_counters(self) -> dict:
        """Lifetime inference counters plus the ASR gating ratio."""
        counters = dict(self._lifetime)
        speech = counters["speech_chunks"]
        counters["asr_per_speech_chunk"] = (
            round(counters["asr_invocations"] / speech, 4) if speech else None
        )
        return counters


session_manager = SessionManager()
