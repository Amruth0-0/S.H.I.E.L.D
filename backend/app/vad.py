import math
import numpy as np
from typing import Tuple
from app.config import settings
from app.logger import logger

try:
    import webrtcvad
    WEBRTCVAD_AVAILABLE = True
except ImportError:
    WEBRTCVAD_AVAILABLE = False
    # webrtcvad is deliberately not in requirements.txt: every measured result
    # (live_eval, decision_latency) uses the RMS energy VAD below.
    logger.info("[VAD] Using RMS energy voice activity detection (webrtcvad not installed).")


class VoiceActivityDetector:
    """
    Voice Activity Detector using WebRTC VAD with an energy-based RMS fallback.
    Filters silent audio chunks to optimize downstream ML pipeline processing.
    """

    def __init__(self, mode: int = settings.VAD_MODE, silence_threshold: float = settings.VAD_SILENCE_THRESHOLD):
        self.mode = mode
        self.silence_threshold = silence_threshold
        self.vad_engine = None

        if WEBRTCVAD_AVAILABLE:
            try:
                self.vad_engine = webrtcvad.Vad(mode)
            except Exception as e:
                logger.error(f"Failed to initialize webrtcvad: {e}")
                self.vad_engine = None

    def is_speech_chunk(self, pcm_bytes: bytes, sample_rate: int = settings.SAMPLE_RATE) -> Tuple[bool, float]:
        """
        Evaluates a PCM audio chunk for voice activity.
        Returns:
            Tuple[is_speech: bool, speech_ratio: float]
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
            audio_samples = np.frombuffer(pcm_bytes, dtype=np.int16)
            if len(audio_samples) == 0:
                return False, 0.0

            # Calculate Root Mean Square (RMS) energy
            rms = np.sqrt(np.mean(audio_samples.astype(np.float64)**2))
            normalized_rms = min(rms / 32768.0, 1.0)

            # Threshold for speech detection (e.g. > 0.015 RMS normalized energy)
            is_speech = bool(normalized_rms >= 0.015)
            return is_speech, round(float(normalized_rms), 4)
        except Exception as e:
            logger.error(f"Error in energy VAD calculation: {e}")
            return True, 1.0


vad_detector = VoiceActivityDetector()
