"""WhisperASRService must use bounded, English-only decoding (no temperature fallback)."""

import asyncio

import numpy as np

from pipeline.asr_service import WhisperASRService


class _FakeWhisper:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return {"text": " you're dead ", "language": "en"}


def test_transcribe_uses_bounded_english_decoding():
    service = WhisperASRService("tiny")
    fake = _FakeWhisper()
    service._model = fake  # skip loading real weights

    pcm = (np.sin(np.linspace(0, 100, 16_000)) * 8000).astype("<i2").tobytes()
    result = asyncio.run(service.transcribe(pcm, 16_000))

    assert result.success and result.transcript == "you're dead"
    [(audio, kwargs)] = fake.calls
    assert audio.dtype == np.float32 and len(audio) == 16_000
    assert kwargs == {
        "fp16": False,
        "language": "en",
        "temperature": 0.0,  # a single greedy decode: no 6-temperature fallback
        "condition_on_previous_text": False,
    }
