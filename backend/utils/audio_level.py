"""Level normalization of audio sent to Whisper (D21).

Off by default: it raised Whisper's WER at every level during validation.
It only amplifies, capped by max_gain_db and a −1 dBFS peak limit, so silence is never
boosted to speech level. SER is skipped because that model scales its own input.
"""

from __future__ import annotations

import numpy as np

FRAME_SAMPLES = 320  # 20 ms at 16 kHz
PEAK_LIMIT = 10 ** (-1.0 / 20.0)  # -1 dBFS
_FULL_SCALE = 32768.0


def dbfs_to_rms(dbfs: float) -> float:
    return float(10.0 ** (dbfs / 20.0))


def active_rms(samples: np.ndarray) -> float:
    """RMS (full scale = 1.0) of the louder half of the 20 ms frames."""
    x = samples.astype(np.float64) / _FULL_SCALE
    n = len(x) // FRAME_SAMPLES
    if n == 0:
        return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    energy = np.mean(x[: n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES) ** 2, axis=1)
    loud = np.sort(energy)[n // 2:]
    return float(np.sqrt(np.mean(loud)))


def level_gain(samples: np.ndarray, target_dbfs: float, max_gain_db: float) -> float:
    """Linear gain (≥ 1) that brings ``samples`` towards ``target_dbfs``."""
    rms = active_rms(samples)
    peak = float(np.max(np.abs(samples))) / _FULL_SCALE if len(samples) else 0.0
    if rms <= 0.0 or peak <= 0.0:
        return 1.0
    gain = min(dbfs_to_rms(target_dbfs) / rms, 10.0 ** (max_gain_db / 20.0), PEAK_LIMIT / peak)
    return max(gain, 1.0)


def normalize_level(pcm: bytes, target_dbfs: float = -20.0, max_gain_db: float = 20.0) -> bytes:
    """``pcm`` (16-bit mono) raised towards ``target_dbfs``; unchanged when no gain applies."""
    samples = np.frombuffer(pcm, dtype=np.int16)
    gain = level_gain(samples, target_dbfs, max_gain_db)
    if gain <= 1.0:
        return pcm
    scaled = np.clip(np.rint(samples.astype(np.float64) * gain), -32768, 32767)
    return scaled.astype(np.int16).tobytes()
