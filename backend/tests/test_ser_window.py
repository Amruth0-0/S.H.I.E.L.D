"""
SER analysis window on the live path (PIPELINE_SER_WINDOW_SECONDS).

Each 0.5 s speech chunk is scored on the last N seconds of audio ending at
the chunk's end, cut from the job's rolling window (``InferenceJob.window``).
"""

from __future__ import annotations

import time

import pytest

from config.settings import settings
from services.inference_worker import InferenceJob, UtteranceSegmenter, asr_context_seconds, run_inference_job
from pipeline.asr_service import MockASRService
from pipeline.moderation_pipeline import ModerationPipeline
from config.pipeline_config import PipelineConfig
from pipeline.ser_service import MockSERInference, ser_analysis_audio
from pipeline.toxicity_service import MockToxicityInference

SR = settings.SAMPLE_RATE
BPS = settings.bytes_per_sample
SECOND = SR * BPS


def test_window_is_the_tail_of_the_context():
    context = bytes(range(250)) * (4 * SECOND // 250)
    chunk = context[-SECOND // 2:]
    out = ser_analysis_audio(chunk, context, 1.5, SR, BPS)
    assert len(out) == int(1.5 * SR) * BPS
    assert out == context[-len(out):]


@pytest.mark.parametrize("window_seconds", [0.25, 0.5])
def test_window_never_shorter_than_the_chunk(window_seconds):
    context = b"\x01" * (2 * SECOND)
    chunk = context[-SECOND // 2:]
    assert ser_analysis_audio(chunk, context, window_seconds, SR, BPS) is chunk


def test_without_context_the_chunk_is_scored():
    chunk = b"\x01" * (SECOND // 2)
    assert ser_analysis_audio(chunk, b"", 1.5, SR, BPS) is chunk


def test_window_clamps_to_the_available_context():
    context = b"\x02" * SECOND  # stream start: only 1 s exists
    chunk = context[-SECOND // 2:]
    assert ser_analysis_audio(chunk, context, 1.5, SR, BPS) == context


class _RecordingSER(MockSERInference):
    def __init__(self):
        super().__init__(simulated_latency_ms=0.0)
        self.lengths: list[int] = []

    async def predict(self, pcm_bytes, sample_rate, trigger_threshold=0.60):
        self.lengths.append(len(pcm_bytes))
        return await super().predict(pcm_bytes, sample_rate, trigger_threshold)


def _job(window_bytes: int) -> InferenceJob:
    window = b"\x03" * window_bytes
    end = 10 * SECOND
    return InferenceJob(
        chunk_id="c", chunk_index=0, pcm=window[-SECOND // 2:], start_ms=9500.0, end_ms=10000.0,
        end_byte=end, window=window, window_start_byte=end - window_bytes, enqueued_at=time.monotonic(),
    )


@pytest.mark.parametrize("window_seconds, expected", [(0.5, SECOND // 2), (1.5, 3 * SECOND // 2)])
async def test_run_inference_job_scores_the_configured_window(window_seconds, expected):
    ser = _RecordingSER()
    pipeline = ModerationPipeline(
        ser=ser, asr=MockASRService(), toxicity=MockToxicityInference(),
        config=PipelineConfig(ser_window_seconds=window_seconds),
    )
    segmenter = UtteranceSegmenter(SECOND // 2, 4 * SECOND, SECOND // 2)
    await run_inference_job(pipeline, "s", _job(4 * SECOND), segmenter, SR)
    assert ser.lengths[0] == expected


def test_rolling_context_covers_the_ser_window(monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_SER_WINDOW_SECONDS", 6.0)
    assert asr_context_seconds() == 6.0
    monkeypatch.setattr(settings, "PIPELINE_SER_WINDOW_SECONDS", 1.5)
    assert asr_context_seconds() == max(settings.PIPELINE_ASR_WINDOW_SECONDS, settings.PIPELINE_UTTERANCE_MAX_SECONDS)
