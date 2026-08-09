import time
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from app.config import settings
from app.logger import logger


class SessionStats(BaseModel):
    session_id: str
    created_at: float = Field(default_factory=time.time)
    bytes_received: int = 0
    chunks_produced: int = 0
    speech_chunks: int = 0
    dropped_chunks: int = 0
    is_active: bool = True

    @property
    def duration_seconds(self) -> float:
        return round(time.time() - self.created_at, 2)


class SessionManager:
    """Manages active streaming sessions, authentication, and session statistics."""

    def __init__(self):
        self._sessions: Dict[str, SessionStats] = {}

    def validate_token(self, token: Optional[str]) -> bool:
        """Validates the authentication token against the configured secret."""
        if not settings.AUTH_SECRET_TOKEN:
            return True
        return token == settings.AUTH_SECRET_TOKEN

    def create_session(self, session_id: str, token: Optional[str]) -> Optional[SessionStats]:
        """Creates and registers a new streaming session if authorized."""
        if not self.validate_token(token):
            logger.warning(f"Unauthorized session connection attempt for session_id '{session_id}'")
            return None

        if session_id in self._sessions:
            logger.info(f"Re-initializing session statistics for existing session_id '{session_id}'")

        session = SessionStats(session_id=session_id)
        self._sessions[session_id] = session
        logger.info(f"Streaming session created: {session_id}")
        return session

    def get_session(self, session_id: str) -> Optional[SessionStats]:
        return self._sessions.get(session_id)

    def remove_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].is_active = False
            logger.info(f"Session ended and cleaned up: {session_id} (Stats: {self._sessions[session_id].model_dump()})")
            del self._sessions[session_id]

    def get_active_sessions(self) -> List[dict]:
        return [
            {
                "session_id": s.session_id,
                "duration_seconds": s.duration_seconds,
                "bytes_received": s.bytes_received,
                "chunks_produced": s.chunks_produced,
                "speech_chunks": s.speech_chunks,
                "dropped_chunks": s.dropped_chunks,
                "is_active": s.is_active
            }
            for s in self._sessions.values()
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
        }


session_manager = SessionManager()
