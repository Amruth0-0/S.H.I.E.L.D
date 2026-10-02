"""
test_latency_logger.py
──────────────────────
Unit tests for pipeline.latency_logger and evaluation.latency_analysis.
"""

from __future__ import annotations

import time

from pipeline.decision_engine import ModerationDecision
from pipeline.latency_logger import latency_logger
from evaluation.latency_analysis import compute_percentile, analyze
from evaluation.intercept_evaluation import InterceptRecord, compute_miss_rate, compute_false_mute_rate


def _make_decision(**kwargs) -> ModerationDecision:
    """Helper to build ModerationDecision with default values."""
    defaults = dict(
        action="allow",
        reason="test",
        fusion_score=0.0,
        emotion="neutral",
        emotion_confidence=0.1,
        ser_triggered=False,
        transcript="",
        asr_success=True,
        asr_fallback=False,
        toxicity_label="safe",
        toxicity_confidence=0.0,
        session_id="test_session",
        timestamp=time.time(),
        ser_latency_ms=10.0,
        asr_latency_ms=0.0,
        toxicity_latency_ms=0.0,
        total_latency_ms=10.0,
    )
    defaults.update(kwargs)
    return ModerationDecision(**defaults)


def test_latency_logger_returns_record() -> None:
    decision = _make_decision()
    record = latency_logger.record(decision, chunk_index=5)
    assert record.chunk_index == 5
    assert record.session_id == "test_session"
    assert record.total_latency_ms == 10.0


def test_latency_logger_pipeline_path_allow_fast() -> None:
    decision = _make_decision(ser_triggered=False)
    record = latency_logger.record(decision, chunk_index=0)
    assert record.pipeline_path == "allow_fast"


def test_latency_logger_pipeline_path_asr_fallback() -> None:
    decision = _make_decision(ser_triggered=True, asr_fallback=True)
    record = latency_logger.record(decision, chunk_index=0)
    assert record.pipeline_path == "asr_fallback"


def test_latency_logger_pipeline_path_full() -> None:
    decision = _make_decision(ser_triggered=True, asr_fallback=False)
    record = latency_logger.record(decision, chunk_index=0)
    assert record.pipeline_path == "full"


def test_compute_percentile_p50() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    p50 = compute_percentile(values, 50.0)
    assert p50 == 30.0


def test_compute_percentile_p99() -> None:
    values = [float(i) for i in range(1, 101)]
    p99 = compute_percentile(values, 99.0)
    assert p99 >= 99.0


def test_analyze_overall_latency() -> None:
    records = [
        {"total_latency_ms": 100.0, "ser_latency_ms": 50.0, "pipeline_path": "full"},
        {"total_latency_ms": 200.0, "ser_latency_ms": 60.0, "pipeline_path": "full"}
    ]
    result = analyze(records)
    assert "overall_latency" in result
    assert "p50" in result["overall_latency"]
    assert "by_stage" in result
    assert "sample_count" in result
    assert result["sample_count"] == 2


def test_analyze_recommended_buffer() -> None:
    # 800 ms p99 -> 800 * 1.2 = 960 -> min allowed is 1500
    records = [{"total_latency_ms": 800.0}] * 100
    result = analyze(records)
    assert result["recommended_buffer_ms"] == 1500.0

    # 2000 ms p99 -> 2000 * 1.2 = 2400
    records_2 = [{"total_latency_ms": 2000.0}] * 100
    result_2 = analyze(records_2)
    assert result_2["recommended_buffer_ms"] == 2400.0


def test_compute_miss_rate_all_late() -> None:
    events = [
        InterceptRecord(
            chunk_index=0, action="mute", outcome="late", total_latency_ms=100.0,
            ground_truth_label="toxic", buffer_length_ms=1500.0, capture_timestamp=0.0, decision_timestamp=0.1
        )
    ]
    miss_rate = compute_miss_rate(events)
    assert miss_rate == 1.0


def test_compute_false_mute_rate_zero() -> None:
    events = [
        InterceptRecord(
            chunk_index=0, action="allow", outcome="pass_through", total_latency_ms=100.0,
            ground_truth_label="safe", buffer_length_ms=1500.0, capture_timestamp=0.0, decision_timestamp=0.1
        )
    ]
    false_mute_rate = compute_false_mute_rate(events)
    assert false_mute_rate == 0.0
