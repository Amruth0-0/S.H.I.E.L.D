"""
pipeline/audio_level.py
───────────────────────
Level normalization of the audio sent to Whisper (decisions.md D21), applied
only with ``PIPELINE_INPUT_NORMALIZE=true``: on validation it raised Whisper's
WER at every input level, so it is off by default.

Whisper's log-mel features are not gain invariant (``(log10(mel) + 4) / 4``),
so an utterance from a quiet microphone looks different from the same words
at a normal level. :func:`normalize_level` raises an utterance towards a
target loudness:

- loudness is the RMS of its louder 20 ms frames (the top half), so pauses
  inside the utterance do not count as quiet speech;
- the gain is capped at ``max_gain_db`` and by a −1 dBFS peak limit, so
  silence or faint noise is never blown up to speech level;
- it only amplifies: loud audio is passed through unchanged.

Only VAD-gated utterances reach this function (the segmenter cuts ASR windows
from speech chunks). SER is not normalized here: the model scales its input
waveform to unit variance itself (``shield_models/ser/model.py``
``normalize_waveform``), so a gain changes nothing there.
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
