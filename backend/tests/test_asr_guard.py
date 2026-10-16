"""Hallucination guard between Whisper and the toxicity model (pipeline/asr_guard.py)."""

from __future__ import annotations

import asyncio

import pytest

from pipeline.asr_guard import AsrGuardConfig, check_transcript, compression_ratio, longest_word_run
from pipeline.asr_service import ASRResult, MockASRService, decode_confidence
from pipeline.moderation_pipeline import ModerationPipeline
from pipeline.ser_service import MockSERInference
from pipeline.toxicity_service import MockToxicityInference

CONFIG = AsrGuardConfig(
    max_compression_ratio=2.4, min_avg_logprob=-1.0, max_no_speech_prob=0.8, max_word_repeats=5
)


def _check(text: str, **fields) -> str | None:
    return check_transcript(ASRResult(transcript=text, **fields), CONFIG)


# ── Degenerate output is rejected ──────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H",          # the live-eval false mute
    "H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H-H",
    "the the the the the the the",
    "Go away. Go away. Go away. Go away. Go away. Go away. Go away. Go away. Go away.",
])
def test_repetitive_hallucinations_are_rejected(text):
    assert _check(text) is not None


def test_long_repeated_phrase_trips_compression_ratio():
    text = "you are so annoying and " * 8
    assert longest_word_run(text) == 1
    assert compression_ratio(text) > 2.4
    assert "compression ratio" in _check(text)


def test_low_confidence_decode_is_rejected():
    assert "log-prob" in _check("you annoying piece of trash", avg_logprob=-1.4, no_speech_prob=0.1)


def test_probable_non_speech_is_rejected():
    assert "no-speech" in _check("thank you", avg_logprob=-0.5, no_speech_prob=0.93)


# ── Normal speech passes ───────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Go away, you annoying piece of trash.",
    "I hate you, you are worthless garbage.",
    "No, no, no, no!",                                     # emphatic repeats are speech
    "If you can do that, shut up, shut up, shut up.",      # real MuTox clip transcript
    "Don't waste your fucking time. It's just stupid. Just stupid.",
    "ok",
])
def test_normal_sentences_pass(text):
    # Decode stats inside the range seen on 59 real MuTox clips with whisper-tiny
    # (avg log-prob -0.19 … -0.85, no-speech <= 0.17, compression <= 1.34).
    assert _check(text, avg_logprob=-0.85, no_speech_prob=0.17) is None


def test_missing_decode_stats_skip_those_checks():
    assert _check("you annoying piece of trash") is None
    assert _check("") is None


def test_decode_confidence_weights_segments_by_tokens():
    segments = [
        {"tokens": [1, 2, 3], "avg_logprob": -0.2, "no_speech_prob": 0.1},
        {"tokens": [4], "avg_logprob": -1.0, "no_speech_prob": 0.3},
    ]
    assert decode_confidence(segments) == (pytest.approx(-0.4), 0.3)
    assert decode_confidence([]) == (None, None)


# ── Pipeline: a rejected transcript never reaches the toxicity model ───────────

class CountingToxicity(MockToxicityInference):
    def __init__(self) -> None:
        super().__init__(forced_label="toxic", forced_confidence=0.97, simulated_latency_ms=0.0)
        self.texts: list[str] = []

    async def classify(self, text):
        self.texts.append(text)
        return await super().classify(text)


def _decide(transcript: str):
    toxicity = CountingToxicity()
    pipeline = ModerationPipeline(
        ser=MockSERInference(forced_emotion="angry", forced_confidence=0.9, simulated_latency_ms=0.0),
        asr=MockASRService(forced_transcript=transcript, simulated_latency_ms=0.0),
        toxicity=toxicity,
    )
    decision = asyncio.run(pipeline.process(b"\x01\x00" * 8000, "guard_session", 16000))
    return decision, toxicity.texts


def test_hallucination_is_treated_as_empty_transcript(caplog):
    decision, classified = _decide("H-H-H-H-H-H-H-H-H-H-H-H")
    assert classified == []                 # no toxicity call
    assert decision.transcript == ""
    assert decision.toxicity_label == "unknown"
    assert decision.action not in ("mute", "mask")
    assert "ASR output rejected" in caplog.text


def test_real_sentence_still_reaches_toxicity():
    decision, classified = _decide("Go away, you annoying piece of trash.")
    assert classified == ["Go away, you annoying piece of trash."]
    assert decision.action == "mute"
