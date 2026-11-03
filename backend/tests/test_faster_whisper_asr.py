"""FasterWhisperASRService (ASR_ENGINE=faster): bounded decoding, the ASRResult
contract the hallucination guard relies on, and factory selection.

faster-whisper is never imported for real: a fake ``faster_whisper`` module
stands in, so no package or model download is needed.
"""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import numpy as np

from config.settings import Settings, settings
from pipeline import factory
from pipeline.asr_guard import AsrGuardConfig, check_transcript
from pipeline.asr_service import FasterWhisperASRService

PCM_1S = (np.sin(np.linspace(0, 100, 16_000)) * 8000).astype("<i2").tobytes()


def _segment(text, avg_logprob=-0.3, no_speech_prob=0.05, tokens=(1, 2, 3)):
    return SimpleNamespace(text=text, avg_logprob=avg_logprob, no_speech_prob=no_speech_prob, tokens=list(tokens))


class _FakeModel:
    """Mimics faster_whisper.WhisperModel: transcribe -> (lazy segments, info)."""

    def __init__(self, segments=(), language="en", error=None):
        self.calls = []
        self._segments = list(segments)
        self._language = language
        self._error = error

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        if self._error:
            raise self._error
        return iter(self._segments), SimpleNamespace(language=self._language)


def _service(model: _FakeModel) -> FasterWhisperASRService:
    service = FasterWhisperASRService("tiny.en")
    service._model = model  # skip loading real weights
    return service


def test_transcribe_uses_bounded_greedy_english_decoding():
    fake = _FakeModel([_segment(" you're")])
    result = asyncio.run(_service(fake).transcribe(PCM_1S, 16_000))

    assert result.success and not result.fallback
    [(audio, kwargs)] = fake.calls
    assert audio.dtype == np.float32 and len(audio) == 16_000
    assert kwargs == {
        "language": "en",
        "temperature": 0.0,  # no temperature fallback (D7)
        "condition_on_previous_text": False,
        "beam_size": 1,
    }


def test_segments_are_joined_and_confidence_is_reported():
    fake = _FakeModel([
        _segment(" You're", avg_logprob=-0.2, no_speech_prob=0.1, tokens=[1, 2, 3]),
        _segment(" dead.", avg_logprob=-0.6, no_speech_prob=0.3, tokens=[4]),
    ])
    result = asyncio.run(_service(fake).transcribe(PCM_1S, 16_000))

    assert result.transcript == "You're dead."
    assert result.language == "en"
    # Token-weighted, like WhisperASRService: (3*-0.2 + 1*-0.6) / 4
    assert result.avg_logprob == -0.3
    assert result.no_speech_prob == 0.3


def test_hallucination_guard_sees_faster_whisper_confidence():
    config = AsrGuardConfig(
        max_compression_ratio=2.4, min_avg_logprob=-1.0, max_no_speech_prob=0.8, max_word_repeats=5
    )
    noise = asyncio.run(_service(_FakeModel([_segment(" Thank you.", no_speech_prob=0.95)])).transcribe(PCM_1S, 16_000))
    unsure = asyncio.run(_service(_FakeModel([_segment(" you idiot", avg_logprob=-1.4)])).transcribe(PCM_1S, 16_000))
    speech = asyncio.run(_service(_FakeModel([_segment(" you idiot")])).transcribe(PCM_1S, 16_000))

    assert "no-speech" in check_transcript(noise, config)
    assert "log-prob" in check_transcript(unsure, config)
    assert check_transcript(speech, config) is None


def test_no_segments_gives_empty_transcript_without_confidence():
    result = asyncio.run(_service(_FakeModel([])).transcribe(PCM_1S, 16_000))
    assert result.success and result.transcript == ""
    assert result.avg_logprob is None and result.no_speech_prob is None


def test_empty_audio_skips_the_model():
    fake = _FakeModel([_segment(" x")])
    result = asyncio.run(_service(fake).transcribe(b"", 16_000))
    assert result.success and result.transcript == "" and fake.calls == []


def test_decode_error_returns_fallback():
    result = asyncio.run(_service(_FakeModel(error=RuntimeError("ctranslate2 boom"))).transcribe(PCM_1S, 16_000))
    assert not result.success and result.fallback
    assert result.transcript == "" and "boom" in result.error


def _fake_faster_whisper(monkeypatch) -> list:
    created = []

    class WhisperModel(_FakeModel):
        def __init__(self, model, **kwargs):
            super().__init__([_segment(" hi")])
            created.append((model, kwargs))

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=WhisperModel))
    return created


def test_load_uses_int8_cpu_and_configured_threads(monkeypatch):
    created = _fake_faster_whisper(monkeypatch)
    service = FasterWhisperASRService("/cache/faster-whisper/tiny.en", cpu_threads=3)
    service.load()
    service.load()  # idempotent

    assert service.is_loaded
    assert created == [
        ("/cache/faster-whisper/tiny.en", {"device": "cpu", "compute_type": "int8", "cpu_threads": 3})
    ]


def test_factory_selects_faster_whisper_from_offline_cache(monkeypatch, tmp_path):
    created = _fake_faster_whisper(monkeypatch)
    # Keep the other stages from loading real weights: they fail and are reported.
    for module in ("shield_models.inference.ser_inference", "shield_models.inference.toxicity_inference"):
        monkeypatch.setitem(sys.modules, module, types.ModuleType(module))
    model_dir = tmp_path / "faster-whisper" / "base.en"
    model_dir.mkdir(parents=True)
    (model_dir / "model.bin").write_bytes(b"weights")

    cfg = settings.model_copy(update={
        "ASR_ENGINE": "faster",
        "FASTER_WHISPER_MODEL": "base.en",
        "ASR_CPU_THREADS": 2,
        "SHIELD_MODELS_CACHE_DIR": str(tmp_path),
    })
    runtime = factory.build_real_runtime(cfg)
    try:
        status = runtime.models["asr"]
        assert status.loaded and status.implementation == "FasterWhisperASRService"
        assert status.detail == "faster-whisper-base.en int8 (local cache)"
        assert created == [(str(model_dir), {"device": "cpu", "compute_type": "int8", "cpu_threads": 2})]
        assert not runtime.ready  # SER / toxicity were stubbed out
    finally:
        runtime.executor.shutdown(wait=False)


def test_default_engine_is_faster_whisper_base_en_int8():
    fields = Settings.model_fields
    assert fields["ASR_ENGINE"].default == "faster"  # D13
    assert fields["FASTER_WHISPER_MODEL"].default == "base.en"  # D26
    assert fields["FASTER_WHISPER_COMPUTE_TYPE"].default == "int8"
