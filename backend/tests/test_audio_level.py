"""Level normalization of Whisper input and the VAD engines (decisions.md D21)."""

from __future__ import annotations

import numpy as np
import pytest

from config.settings import settings
from services.inference_worker import asr_input_audio
from services.vad import WEBRTCVAD_AVAILABLE, AdaptiveEnergyGate, VoiceActivityDetector, build_vad, vad_engine_name
from utils.audio_level import active_rms, normalize_level

SR = 16_000


def _pcm(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def _tone(dbfs: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return np.sqrt(2) * 10 ** (dbfs / 20) * np.sin(2 * np.pi * 220 * t)


def _rms_db(pcm: bytes) -> float:
    return 20 * np.log10(active_rms(np.frombuffer(pcm, dtype=np.int16)))


def test_quiet_utterance_is_raised_to_target():
    out = normalize_level(_pcm(_tone(-35.0)), target_dbfs=-20.0, max_gain_db=20.0)
    assert _rms_db(out) == pytest.approx(-20.0, abs=0.2)


def test_gain_is_capped():
    out = normalize_level(_pcm(_tone(-60.0)), target_dbfs=-20.0, max_gain_db=20.0)
    assert _rms_db(out) == pytest.approx(-40.0, abs=0.3)


def test_loud_audio_is_not_attenuated():
    pcm = _pcm(_tone(-10.0))
    assert normalize_level(pcm, target_dbfs=-20.0) == pcm


def test_peak_limit_holds():
    # A quiet utterance with one loud click: the click caps the gain.
    x = _tone(-40.0)
    x[100] = 0.5
    out = np.frombuffer(normalize_level(_pcm(x), -20.0, 20.0), dtype=np.int16)
    assert np.max(np.abs(out)) / 32768.0 <= 10 ** (-1 / 20) + 1e-3


def test_pauses_do_not_count_as_quiet_speech():
    # Half speech at -19 dBFS, half silence: already above target, nothing to raise
    # (the plain RMS, -22 dBFS, would ask for gain).
    x = np.concatenate([_tone(-19.0, 0.5), np.zeros(SR // 2)])
    pcm = _pcm(x)
    assert normalize_level(pcm, -20.0, 20.0) == pcm


def test_digital_silence_is_unchanged():
    pcm = bytes(SR * 2)
    assert normalize_level(pcm) == pcm


def test_asr_input_follows_setting(monkeypatch):
    pcm = _pcm(_tone(-40.0))
    monkeypatch.setattr(settings, "PIPELINE_INPUT_NORMALIZE", False)
    assert asr_input_audio(pcm) == pcm
    monkeypatch.setattr(settings, "PIPELINE_INPUT_NORMALIZE", True)
    assert _rms_db(asr_input_audio(pcm)) > -40.0 + 15.0


def test_adaptive_gate_follows_noise_floor():
    gate = AdaptiveEnergyGate(min_rms=0.003, max_rms=0.015, floor_ratio=3.0)
    for _ in range(20):
        gate.is_speech(0.001)            # quiet room: floor 0.001
    assert gate.threshold == pytest.approx(0.003)
    assert gate.is_speech(0.006)         # quiet speech, below the old 0.015
    for _ in range(40):
        gate.is_speech(0.004)            # noisier room
    assert gate.threshold == pytest.approx(0.012)
    assert not gate.is_speech(0.006)


def test_adaptive_gate_never_stricter_than_fixed():
    gate = AdaptiveEnergyGate(min_rms=0.003, max_rms=0.015, floor_ratio=3.0)
    for _ in range(40):
        gate.is_speech(0.05)             # loud noise everywhere
    assert gate.threshold == pytest.approx(0.015)


def test_fixed_energy_vad_is_the_old_check(monkeypatch):
    monkeypatch.setattr(settings, "VAD_ENERGY_ADAPTIVE", False)
    vad = VoiceActivityDetector(engine="energy")
    assert vad.engine_name == "energy_fixed"
    assert vad.is_speech_chunk(_pcm(_tone(-36.0, 0.5)))[0] is True    # RMS 0.0158
    assert vad.is_speech_chunk(_pcm(_tone(-37.0, 0.5)))[0] is False   # RMS 0.0141


def test_build_vad_gives_independent_detectors(monkeypatch):
    monkeypatch.setattr(settings, "VAD_ENGINE", "energy")
    monkeypatch.setattr(settings, "VAD_ENERGY_ADAPTIVE", True)
    a, b = build_vad(), build_vad()
    assert a is not b and a.energy_gate is not b.energy_gate
    assert vad_engine_name(settings) == "energy_adaptive"


@pytest.mark.skipif(not WEBRTCVAD_AVAILABLE, reason="webrtcvad-wheels not installed")
def test_webrtc_is_the_default_engine(monkeypatch):
    monkeypatch.setattr(settings, "VAD_ENGINE", "auto")
    vad = build_vad()
    assert vad.engine_name == "webrtc" and vad_engine_name(settings) == "webrtc"
    assert vad.is_speech_chunk(bytes(settings.chunk_bytes)) == (False, 0.0)
