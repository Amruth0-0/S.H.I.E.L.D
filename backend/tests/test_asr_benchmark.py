"""evaluation/asr_benchmark.py with mock ASR services (no models, no dataset)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from evaluation import asr_benchmark
from pipeline.asr_guard import AsrGuardConfig
from pipeline.asr_service import MockASRService

GUARD = AsrGuardConfig(max_compression_ratio=2.4, min_avg_logprob=-1.0, max_no_speech_prob=0.8, max_word_repeats=5)


def _clip(name: str, transcript: str, seconds: float):
    return SimpleNamespace(file=name, transcript=transcript), b"\x01\x00" * int(16_000 * seconds)


def test_run_engine_and_summary():
    clips = [_clip("crema1_a.wav", "this is a mock transcription", 2.0), _clip("mxab.wav", "something else", 6.0)]
    service = MockASRService("This is a mock transcription.", simulated_latency_ms=1.0)
    records = asyncio.run(asr_benchmark.run_engines({"mock": service}, clips, GUARD))["mock"]

    assert [r["corpus"] for r in records] == ["crema-d", "mutox"]
    summary = asr_benchmark.summarise(records, max_window_s=4.0)
    assert summary["clips"] == 2 and summary["failed"] == 0
    assert summary["wer_by_corpus"]["crema-d"] == 0.0
    assert summary["wer_by_corpus"]["mutox"] > 0
    assert summary["latency_ms"]["n"] == 2
    assert summary["latency_ms_utterance_sized"]["n"] == 1  # only the 2 s clip

    report = {
        "data_dir": "x", "clips": 2, "hardware": "cpu", "threads": 4, "load_note": "idle",
        "max_window_s": 4.0, "commit": "abc", "timestamp": "now",
        "engines": {"mock": {**summary, "load_seconds": 0.1}},
    }
    assert "| mock | 71.4% | 0.0% | 250.0% |" in asr_benchmark.format_markdown(report)


def test_failed_calls_count_as_deletions():
    clips = [_clip("crema1_a.wav", "two words", 1.0)]
    services = {"ok": MockASRService("two words", simulated_latency_ms=1.0),
                "bad": MockASRService(should_fail=True, simulated_latency_ms=1.0)}
    per_engine = asyncio.run(asr_benchmark.run_engines(services, clips, GUARD))
    assert asr_benchmark.summarise(per_engine["ok"], max_window_s=4.0)["wer"] == 0.0
    records = per_engine["bad"]
    summary = asr_benchmark.summarise(records, max_window_s=4.0)
    assert summary["failed"] == 1 and summary["wer"] == 1.0


def test_unknown_engine_is_rejected():
    with pytest.raises(ValueError, match="unknown engine"):
        asr_benchmark.build_service("vosk:small", 4, None, None)
