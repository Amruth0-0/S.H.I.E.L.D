"""
services/audio_file.py
──────────────────────
Decodes an uploaded audio file into the pipeline's audio contract:
16 kHz, mono, 16-bit little-endian PCM.

Accepted inputs
───────────────
- Container formats read by soundfile/libsndfile (WAV, FLAC, MP3, OGG, …),
  any sample rate or channel count — downmixed to mono and resampled.
- Raw PCM (``Content-Type: application/octet-stream`` or ``audio/L16``,
  or any body without a recognised container header), which must already be
  16 kHz mono s16le.
"""

from __future__ import annotations

import io
from math import gcd

import numpy as np

from config.settings import settings

RAW_PCM_CONTENT_TYPES = {"application/octet-stream", "audio/l16", "audio/pcm"}


class AudioDecodeError(ValueError):
    """The upload is not decodable audio."""


def _is_container(data: bytes) -> bool:
    return data[:4] in (b"RIFF", b"fLaC", b"OggS", b"FORM", b"RF64") or data[:3] == b"ID3" or (
        len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0  # MPEG frame sync
    )


def decode_audio_upload(data: bytes, content_type: str = "") -> bytes:
    """Return 16 kHz mono s16le PCM for an uploaded file.

    Raises:
        AudioDecodeError: empty, undecodable, or odd-length raw PCM.
    """
    if not data:
        raise AudioDecodeError("Uploaded file is empty.")

    mime = content_type.split(";")[0].strip().lower()
    if mime in RAW_PCM_CONTENT_TYPES and not _is_container(data):
        if len(data) % settings.bytes_per_sample:
            raise AudioDecodeError("Raw PCM must be 16-bit samples (even byte length).")
        return data

    try:
        import soundfile as sf

        samples, sample_rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001 — libsndfile raises a variety of errors
        raise AudioDecodeError(
            "Unsupported or corrupt audio file. Upload WAV, FLAC or MP3, "
            "or raw 16 kHz mono 16-bit PCM as application/octet-stream."
        ) from exc

    mono = samples.mean(axis=1)
    if sample_rate != settings.SAMPLE_RATE:
        from scipy.signal import resample_poly

        g = gcd(int(sample_rate), settings.SAMPLE_RATE)
        mono = resample_poly(mono, settings.SAMPLE_RATE // g, int(sample_rate) // g)

    return (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
