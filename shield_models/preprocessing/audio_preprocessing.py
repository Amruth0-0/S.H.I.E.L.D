"""
audio_preprocessing.py
=======================
S.H.I.E.L.D. Audio Preprocessing Pipeline

Handles all audio standardization, normalization, silence trimming,
fixed-length padding/truncation, and data augmentation for Speech Emotion
Recognition (SER) models.

Standard output format:
  - WAV format
  - Mono channel
  - 16 kHz sampling rate
  - Fixed duration (default 3 seconds)
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ─── Optional heavy imports (graceful degradation) ────────────────────────────
try:
    import librosa
    import soundfile as sf

    _LIBROSA_AVAILABLE = True
except ImportError:  # pragma: no cover
    _LIBROSA_AVAILABLE = False
    logger.warning("librosa/soundfile not installed. Audio preprocessing unavailable.")


# ─── Constants ────────────────────────────────────────────────────────────────

TARGET_SAMPLE_RATE: int = 16_000  # Hz
TARGET_DURATION: float = 3.0      # seconds
TOP_DB: float = 30.0              # silence threshold (dB below reference)


# ─── AudioPreprocessor ────────────────────────────────────────────────────────


class AudioPreprocessor:
    """Standardize and augment audio waveforms for SER model training.

    Args:
        sample_rate: Target sample rate in Hz. Defaults to 16 000.
        duration: Fixed clip duration in seconds. Defaults to 3.0.
        top_db: Silence threshold in dB below the peak. Defaults to 30.
        normalize: Whether to apply peak normalization. Defaults to True.
        trim_silence: Whether to remove leading/trailing silence. Defaults to True.
    """

    def __init__(
        self,
        sample_rate: int = TARGET_SAMPLE_RATE,
        duration: float = TARGET_DURATION,
        top_db: float = TOP_DB,
        normalize: bool = True,
        trim_silence: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.duration = duration
        self.top_db = top_db
        self.normalize = normalize
        self.trim_silence = trim_silence
        self._target_len = int(sample_rate * duration)

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, path: str | Path) -> np.ndarray:
        """Load an audio file and return a mono 1-D float32 waveform.

        Args:
            path: Path to any audio file supported by librosa / soundfile.

        Returns:
            Mono waveform resampled to ``self.sample_rate``.

        Raises:
            ImportError: If librosa is not installed.
            FileNotFoundError: If the audio file does not exist.
        """
        self._require_librosa()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        audio, sr = librosa.load(str(path), sr=self.sample_rate, mono=True)
        return audio.astype(np.float32)

    def preprocess(self, audio: np.ndarray) -> np.ndarray:
        """Apply the full standardization pipeline to a waveform.

        Pipeline stages (in order):
          1. Silence trimming (optional)
          2. Peak normalization (optional)
          3. Fixed-length padding / truncation

        Args:
            audio: Raw 1-D float32 waveform at ``self.sample_rate``.

        Returns:
            Preprocessed waveform of exactly ``self._target_len`` samples.
        """
        if self.trim_silence:
            audio = self._trim_silence(audio)
        if self.normalize:
            audio = self._normalize(audio)
        audio = self._pad_or_truncate(audio)
        return audio

    def load_and_preprocess(self, path: str | Path) -> np.ndarray:
        """Convenience method: load + preprocess in one call."""
        return self.preprocess(self.load(path))

    def save(self, audio: np.ndarray, dest: str | Path) -> None:
        """Save a waveform as a WAV file.

        Args:
            audio: 1-D float32 waveform.
            dest: Destination path (parent directories are created automatically).
        """
        self._require_librosa()
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), audio, self.sample_rate, subtype="PCM_16")
        logger.debug("Saved audio: %s", dest)

    # ── Augmentation ─────────────────────────────────────────────────────────

    def augment(
        self,
        audio: np.ndarray,
        techniques: Optional[list[str]] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Apply one or more augmentation techniques to a waveform.

        Args:
            audio: 1-D float32 waveform (already preprocessed to fixed length).
            techniques: Subset of ``['time_stretch', 'pitch_shift',
                'noise', 'volume']``. All four are used when *None*.
            seed: Optional random seed for reproducibility.

        Returns:
            Augmented waveform (same length as input after re-padding).
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        available = ["time_stretch", "pitch_shift", "noise", "volume"]
        techniques = techniques or available
        augmented = audio.copy()

        for technique in techniques:
            if technique == "time_stretch":
                augmented = self._time_stretch(augmented)
            elif technique == "pitch_shift":
                augmented = self._pitch_shift(augmented)
            elif technique == "noise":
                augmented = self._add_noise(augmented)
            elif technique == "volume":
                augmented = self._volume_perturbation(augmented)
            else:
                logger.warning("Unknown augmentation technique: %s", technique)

        # Re-normalize and re-pad after augmentation
        if self.normalize:
            augmented = self._normalize(augmented)
        augmented = self._pad_or_truncate(augmented)
        return augmented

    def time_stretch(self, audio: np.ndarray, rate: Optional[float] = None) -> np.ndarray:
        """Public wrapper around time stretching."""
        return self._time_stretch(audio, rate=rate)

    def pitch_shift(self, audio: np.ndarray, n_steps: Optional[float] = None) -> np.ndarray:
        """Public wrapper around pitch shifting."""
        return self._pitch_shift(audio, n_steps=n_steps)

    def add_noise(self, audio: np.ndarray, snr_db: Optional[float] = None) -> np.ndarray:
        """Public wrapper around noise injection."""
        return self._add_noise(audio, snr_db=snr_db)

    def volume_perturbation(self, audio: np.ndarray, gain_db: Optional[float] = None) -> np.ndarray:
        """Public wrapper around volume perturbation."""
        return self._volume_perturbation(audio, gain_db=gain_db)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _trim_silence(self, audio: np.ndarray) -> np.ndarray:
        """Remove leading and trailing silence."""
        self._require_librosa()
        trimmed, _ = librosa.effects.trim(audio, top_db=self.top_db)
        return trimmed if len(trimmed) > 0 else audio

    def _normalize(self, audio: np.ndarray) -> np.ndarray:
        """Peak normalization to [-1, 1]."""
        peak = np.max(np.abs(audio))
        if peak > 0:
            return audio / peak
        return audio

    def _pad_or_truncate(self, audio: np.ndarray) -> np.ndarray:
        """Ensure exactly ``self._target_len`` samples via zero-padding or truncation."""
        if len(audio) >= self._target_len:
            return audio[: self._target_len]
        pad_len = self._target_len - len(audio)
        return np.pad(audio, (0, pad_len), mode="constant")

    def _time_stretch(
        self, audio: np.ndarray, rate: Optional[float] = None
    ) -> np.ndarray:
        """Time-stretch without changing pitch.

        Args:
            rate: Stretch factor (>1 speeds up, <1 slows down). Randomly chosen
                  from [0.8, 1.2] when *None*.
        """
        self._require_librosa()
        rate = rate if rate is not None else random.uniform(0.8, 1.2)
        return librosa.effects.time_stretch(audio, rate=rate)

    def _pitch_shift(
        self, audio: np.ndarray, n_steps: Optional[float] = None
    ) -> np.ndarray:
        """Shift pitch by ``n_steps`` semitones.

        Args:
            n_steps: Semitones to shift. Randomly chosen from [-3, 3] when *None*.
        """
        self._require_librosa()
        n_steps = n_steps if n_steps is not None else random.uniform(-3, 3)
        return librosa.effects.pitch_shift(
            audio, sr=self.sample_rate, n_steps=n_steps
        )

    def _add_noise(
        self, audio: np.ndarray, snr_db: Optional[float] = None
    ) -> np.ndarray:
        """Inject additive white Gaussian noise at a target SNR.

        Args:
            snr_db: Signal-to-noise ratio in dB. Randomly chosen from [15, 35] when *None*.
        """
        snr_db = snr_db if snr_db is not None else random.uniform(15.0, 35.0)
        rms_signal = np.sqrt(np.mean(audio ** 2)) + 1e-9
        rms_noise = rms_signal / (10 ** (snr_db / 20))
        noise = np.random.normal(0, rms_noise, size=audio.shape).astype(np.float32)
        return audio + noise

    def _volume_perturbation(
        self, audio: np.ndarray, gain_db: Optional[float] = None
    ) -> np.ndarray:
        """Randomly scale volume.

        Args:
            gain_db: Gain in dB. Randomly chosen from [-6, 6] when *None*.
        """
        gain_db = gain_db if gain_db is not None else random.uniform(-6.0, 6.0)
        gain_linear = 10 ** (gain_db / 20)
        return (audio * gain_linear).astype(np.float32)

    # ── Utility ───────────────────────────────────────────────────────────────

    def get_duration(self, audio: np.ndarray) -> float:
        """Return duration of ``audio`` in seconds."""
        return len(audio) / self.sample_rate

    def process_directory(
        self,
        src_dir: str | Path,
        dest_dir: str | Path,
        extensions: Tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg"),
    ) -> list[Path]:
        """Preprocess all audio files in a directory tree.

        Args:
            src_dir: Root directory to scan for audio files.
            dest_dir: Root directory to write processed WAV files.
            extensions: Tuple of file extensions to include.

        Returns:
            List of output ``Path`` objects for successfully processed files.
        """
        self._require_librosa()
        src_dir = Path(src_dir)
        dest_dir = Path(dest_dir)
        processed: list[Path] = []

        files = [f for f in src_dir.rglob("*") if f.suffix.lower() in extensions]
        logger.info("Processing %d audio files from %s", len(files), src_dir)

        for src_path in files:
            try:
                rel = src_path.relative_to(src_dir)
                dest_path = dest_dir / rel.with_suffix(".wav")
                audio = self.load_and_preprocess(src_path)
                self.save(audio, dest_path)
                processed.append(dest_path)
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to process %s: %s", src_path, exc)

        logger.info("Successfully processed %d / %d files", len(processed), len(files))
        return processed

    @staticmethod
    def _require_librosa() -> None:
        if not _LIBROSA_AVAILABLE:
            raise ImportError(
                "librosa and soundfile are required for audio preprocessing. "
                "Install them with: pip install librosa soundfile"
            )
