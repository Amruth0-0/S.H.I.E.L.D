"""
services/vad.py
──────────
Voice activity detection for 500 ms live chunks (decisions.md D21).

- **WebRTC VAD** (``webrtcvad-wheels``, the default): a chunk is speech when at
  least ``VAD_SILENCE_THRESHOLD`` of its 20 ms frames are voiced at
  aggressiveness ``VAD_MODE``. It models speech, not loudness, so quiet but
  clear speech passes.
- **Energy fallback** (webrtcvad missing, or ``VAD_ENGINE=energy``): chunk RMS
  against ``VAD_ENERGY_THRESHOLD``. With ``VAD_ENERGY_ADAPTIVE`` the threshold
  follows the session's noise floor instead (see :class:`AdaptiveEnergyGate`).
  The fallback is logged as a WARNING at startup: before D21 webrtcvad was not
  installed, a fixed RMS of 0.015 was in use, and quiet microphones passed
  no speech at all without any message.

Both engines keep per-stream state (WebRTC's noise model, the noise floor), so
every session or replayed clip gets its own detector from :func:`build_vad`.
"""

from collections import deque
from typing import Optional, Tuple

import numpy as np

from config.settings import settings
from utils.logger import logger

try:
    import webrtcvad
    WEBRTCVAD_AVAILABLE = True
except ImportError:
    webrtcvad = None
    WEBRTCVAD_AVAILABLE = False

# Noise floor of the adaptive energy gate: this percentile of the RMS of the
# last FLOOR_HISTORY_CHUNKS chunks (250 ms hop, so about 10 s).
FLOOR_PERCENTILE = 10.0
FLOOR_HISTORY_CHUNKS = 40


def chunk_rms(pcm_bytes: bytes) -> float:
    """RMS of 16-bit PCM, full scale = 1.0."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if len(samples) == 0:
        return 0.0
    return min(float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) / 32768.0, 1.0)


class AdaptiveEnergyGate:
    """RMS threshold that follows the stream's noise floor.

    threshold = clamp(floor_ratio × floor, min_rms, max_rms), where floor is a
    low percentile of recent chunk RMS. The ceiling is the old fixed threshold,
    so the gate is never stricter than it; ``min_rms`` keeps a silent room from
    turning faint hiss into speech.
    """

    def __init__(self, min_rms: float, max_rms: float, floor_ratio: float) -> None:
        self.min_rms = min_rms
        self.max_rms = max_rms
        self.floor_ratio = floor_ratio
        self._history: deque = deque(maxlen=FLOOR_HISTORY_CHUNKS)

    @property
    def threshold(self) -> float:
        if not self._history:
            return self.max_rms
        floor = float(np.percentile(self._history, FLOOR_PERCENTILE))
        return min(max(self.floor_ratio * floor, self.min_rms), self.max_rms)

    def is_speech(self, rms: float) -> bool:
        # Decide against the floor seen so far, then learn from this chunk.
        speech = rms >= self.threshold
        self._history.append(rms)
        return speech


class VoiceActivityDetector:
    """WebRTC VAD with an energy fallback, for one audio stream."""

    def __init__(
        self,
        mode: int = settings.VAD_MODE,
        silence_threshold: float = settings.VAD_SILENCE_THRESHOLD,
        engine: Optional[str] = None,
    ):
        self.mode = mode
        self.silence_threshold = silence_threshold
        self.vad_engine = None
        engine = engine or settings.VAD_ENGINE

        if engine != "energy" and WEBRTCVAD_AVAILABLE:
            try:
                self.vad_engine = webrtcvad.Vad(mode)
            except Exception as e:
                logger.error(f"Failed to initialize webrtcvad: {e}")
                self.vad_engine = None

        self.energy_gate = (
            AdaptiveEnergyGate(settings.VAD_ENERGY_MIN_RMS, settings.VAD_ENERGY_THRESHOLD,
                               settings.VAD_ENERGY_FLOOR_RATIO)
            if settings.VAD_ENERGY_ADAPTIVE else None
        )

    @property
    def engine_name(self) -> str:
        if self.vad_engine is not None:
            return "webrtc"
        return "energy_adaptive" if self.energy_gate is not None else "energy_fixed"

    def is_speech_chunk(self, pcm_bytes: bytes, sample_rate: int = settings.SAMPLE_RATE) -> Tuple[bool, float]:
        """
        Evaluates a PCM audio chunk for voice activity.
        Returns:
            Tuple[is_speech: bool, speech_ratio: float] — the ratio is the share
            of voiced frames (WebRTC) or the chunk RMS (energy fallback).
        """
        if not pcm_bytes:
            return False, 0.0

        if self.vad_engine and sample_rate in (8000, 16000, 32000, 48000):
            return self._webrtc_vad_check(pcm_bytes, sample_rate)
        else:
            return self._energy_vad_check(pcm_bytes)

    def _webrtc_vad_check(self, pcm_bytes: bytes, sample_rate: int) -> Tuple[bool, float]:
        # WebRTC VAD requires 10ms, 20ms, or 30ms frames
        # For 16kHz 16-bit mono: 20ms = (16000 * 0.02) * 2 bytes = 640 bytes
        frame_duration_ms = 20
        frame_bytes = int((sample_rate * (frame_duration_ms / 1000.0)) * settings.bytes_per_sample)

        total_frames = len(pcm_bytes) // frame_bytes
        if total_frames == 0:
            return self._energy_vad_check(pcm_bytes)

        speech_frames = 0
        for i in range(total_frames):
            frame = pcm_bytes[i * frame_bytes : (i + 1) * frame_bytes]
            try:
                if self.vad_engine.is_speech(frame, sample_rate):
                    speech_frames += 1
            except Exception:
                # Fallback on frame error
                pass

        speech_ratio = speech_frames / total_frames
        is_speech = speech_ratio >= self.silence_threshold
        return is_speech, round(speech_ratio, 4)

    def _energy_vad_check(self, pcm_bytes: bytes) -> Tuple[bool, float]:
        """RMS energy fallback for voice activity detection."""
        try:
            rms = chunk_rms(pcm_bytes)
            if self.energy_gate is not None:
                is_speech = self.energy_gate.is_speech(rms)
            else:
                is_speech = rms >= settings.VAD_ENERGY_THRESHOLD
            return bool(is_speech), round(rms, 4)
        except Exception as e:
            logger.error(f"Error in energy VAD calculation: {e}")
            return True, 1.0


def build_vad() -> VoiceActivityDetector:
    """A fresh detector for one session or clip, from the current settings."""
    return VoiceActivityDetector(settings.VAD_MODE, settings.VAD_SILENCE_THRESHOLD, settings.VAD_ENGINE)


def vad_engine_name(cfg=settings) -> str:
    """Engine new sessions get under ``cfg``: ``webrtc``, ``energy_adaptive`` or ``energy_fixed``."""
    if cfg.VAD_ENGINE != "energy" and WEBRTCVAD_AVAILABLE:
        return "webrtc"
    return "energy_adaptive" if cfg.VAD_ENERGY_ADAPTIVE else "energy_fixed"


def log_vad_engine() -> None:
    """Startup log line; the energy fallback is a WARNING so it is never silent."""
    name = vad_engine_name()
    if name == "webrtc":
        logger.info(f"[VAD] WebRTC VAD, mode {settings.VAD_MODE}, "
                    f"speech when ≥ {settings.VAD_SILENCE_THRESHOLD:.0%} of 20 ms frames are voiced.")
        return
    reason = ("VAD_ENGINE=energy" if settings.VAD_ENGINE == "energy"
              else "webrtcvad is not installed: pip install -r requirements.txt")
    detail = (f"adaptive threshold {settings.VAD_ENERGY_MIN_RMS}–{settings.VAD_ENERGY_THRESHOLD} RMS"
              if name == "energy_adaptive" else f"fixed threshold {settings.VAD_ENERGY_THRESHOLD} RMS")
    logger.warning(f"[VAD] Energy fallback in use ({reason}); {detail}. "
                   "Quiet microphones may pass less speech than with WebRTC VAD.")
