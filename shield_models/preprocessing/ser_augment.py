"""
ser_augment.py
==============
Waveform degradations used to train and evaluate SER v2.

Conditions (names match ``ser_w2v_evaluation.json``):

- ``clean``   — unchanged
- ``noise10`` — white noise at 10 dB SNR
- ``mic``     — cheap-microphone model: 300–3400 Hz band-pass + soft overdrive clipping
- ``both``    — ``mic`` then ``noise10`` (the "degraded" calibration condition)

Training augmentation (``augment_random``) draws one of: white noise at
5 / 10 / 20 dB, ``mic``, or ``mic`` + noise. All functions are pure numpy /
scipy and deterministic for a given ``numpy.random.Generator``.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

SAMPLE_RATE = 16_000
MIC_BAND_HZ = (300.0, 3400.0)
MIC_DRIVE = 2.5          # gain before clipping; peaks above 1/MIC_DRIVE of full scale clip
TRAIN_SNRS_DB = (5.0, 10.0, 20.0)


def add_white_noise(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise so that signal power / noise power = ``snr_db``."""
    audio = np.asarray(audio, dtype=np.float32)
    power = float(np.mean(audio.astype(np.float64) ** 2))
    if power <= 0.0:
        return audio.copy()
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = rng.standard_normal(audio.shape) * np.sqrt(noise_power)
    return (audio + noise).astype(np.float32)


def cheap_mic(audio: np.ndarray, sample_rate: int = SAMPLE_RATE, drive: float = MIC_DRIVE) -> np.ndarray:
    """Telephone-band band-pass followed by overdrive clipping.

    The output keeps the input's peak level so later SNR maths is unaffected
    by the drive gain.
    """
    from scipy.signal import butter, sosfilt

    audio = np.asarray(audio, dtype=np.float32)
    sos = butter(4, MIC_BAND_HZ, btype="bandpass", fs=sample_rate, output="sos")
    band = sosfilt(sos, audio).astype(np.float32)
    peak = float(np.max(np.abs(band)))
    if peak <= 0.0:
        return band
    clipped = np.clip(band / peak * drive, -1.0, 1.0)
    return (clipped * peak).astype(np.float32)


def apply_condition(audio: np.ndarray, condition: str, rng: np.random.Generator,
                    sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply one named evaluation condition (see module docstring)."""
    if condition == "clean":
        return np.asarray(audio, dtype=np.float32)
    if condition == "noise10":
        return add_white_noise(audio, 10.0, rng)
    if condition == "mic":
        return cheap_mic(audio, sample_rate)
    if condition == "both":
        return add_white_noise(cheap_mic(audio, sample_rate), 10.0, rng)
    raise ValueError(f"Unknown condition '{condition}'; expected one of {sorted(CONDITIONS)}.")


CONDITIONS = ("clean", "noise10", "mic", "both")


def augment_random(audio: np.ndarray, rng: np.random.Generator,
                   sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """One random training degradation: noise (5/10/20 dB), mic, or mic + noise."""
    choices: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "noise": lambda a: add_white_noise(a, float(rng.choice(TRAIN_SNRS_DB)), rng),
        "mic": lambda a: cheap_mic(a, sample_rate),
        "mic+noise": lambda a: add_white_noise(cheap_mic(a, sample_rate),
                                               float(rng.choice(TRAIN_SNRS_DB)), rng),
    }
    kind = list(choices)[int(rng.integers(len(choices)))]
    return choices[kind](audio)
