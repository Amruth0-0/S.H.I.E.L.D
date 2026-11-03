"""
test_health_config.py
─────────────────────
``GET /health`` → ``pipeline.config``: the decision settings the frontend's
Settings → Decision Rules table reads (frontend/src/hooks/useHealthCheck.ts,
``parseEngineConfig``).  Keys are a contract; values must be the effective ones.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from config.settings import Settings, settings
from app.main import app
from services.vad import vad_engine_name
from pipeline import factory

EXPECTED_KEYS = {
    "toxicity_model",
    "asr_fallback",
    "transcribe_all",
    "partial_asr",
    "toxicity_threshold",
    "offensive_threshold",
    "fusion_mute_threshold",
    "fusion_mask_threshold",
    "toxic_mask_ignores_emotion",
    "vad_engine",
    "input_normalize",
}


@pytest.fixture
def settings_runtime():
    """Install a runtime built from the global settings (mock mode in tests)."""
    factory.set_pipeline_runtime(factory.build_runtime_from_settings(settings))
    yield
    factory.set_pipeline_runtime(None)


def test_health_reports_engine_config(settings_runtime):
    body = TestClient(app).get("/health").json()
    config = body["pipeline"]["config"]

    assert set(config) == EXPECTED_KEYS
    assert config == {
        "toxicity_model": settings.PIPELINE_TOXICITY_MODEL,
        "asr_fallback": settings.asr_fallback_mode,
        "transcribe_all": settings.PIPELINE_TRANSCRIBE_ALL,
        "partial_asr": settings.PIPELINE_PARTIAL_ASR,
        "toxicity_threshold": settings.PIPELINE_TOXICITY_THRESHOLD,
        "offensive_threshold": settings.PIPELINE_OFFENSIVE_THRESHOLD,
        "fusion_mute_threshold": settings.PIPELINE_FUSION_MUTE_THRESHOLD,
        "fusion_mask_threshold": settings.PIPELINE_FUSION_MASK_THRESHOLD,
        "toxic_mask_ignores_emotion": settings.PIPELINE_TOXIC_MASK_IGNORES_EMOTION,
        "vad_engine": vad_engine_name(settings),
        "input_normalize": settings.PIPELINE_INPUT_NORMALIZE,
    }


def test_readiness_probe_carries_the_same_config(settings_runtime):
    body = TestClient(app).get("/health/ready").json()
    assert set(body["pipeline"]["config"]) == EXPECTED_KEYS


def test_engine_config_follows_settings():
    cfg = Settings(
        PIPELINE_TOXICITY_MODEL="jigsaw",
        PIPELINE_ASR_FALLBACK="off",
        PIPELINE_TOXICITY_THRESHOLD=0.8,
        PIPELINE_OFFENSIVE_THRESHOLD=0.4,
        PIPELINE_FUSION_MUTE_THRESHOLD=0.75,
        PIPELINE_FUSION_MASK_THRESHOLD=0.6,
        PIPELINE_TOXIC_MASK_IGNORES_EMOTION=True,
        VAD_ENGINE="energy",
        VAD_ENERGY_ADAPTIVE=False,
        PIPELINE_INPUT_NORMALIZE=False,
    )
    config = factory.engine_config(cfg, factory.build_pipeline_config(cfg))
    assert config == {
        "toxicity_model": "jigsaw",
        "asr_fallback": "off",
        "transcribe_all": False,
        "partial_asr": "off",
        "toxicity_threshold": 0.8,
        "offensive_threshold": 0.4,
        "fusion_mute_threshold": 0.75,
        "fusion_mask_threshold": 0.6,
        "toxic_mask_ignores_emotion": True,
        "vad_engine": "energy_fixed",
        "input_normalize": False,
    }


def test_mute_threshold_comes_from_thresholds_file(tmp_path):
    """With PIPELINE_THRESHOLDS_FILE present, fusion_theta is the effective mute threshold."""
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"fusion_theta": 0.62}), encoding="utf-8")
    cfg = Settings(PIPELINE_THRESHOLDS_FILE=str(path), PIPELINE_FUSION_MUTE_THRESHOLD=0.7)

    config = factory.engine_config(cfg, factory.build_pipeline_config(cfg))
    assert config["fusion_mute_threshold"] == pytest.approx(0.62)


def test_missing_thresholds_file_keeps_the_setting(tmp_path):
    cfg = Settings(
        PIPELINE_THRESHOLDS_FILE=str(tmp_path / "missing.json"), PIPELINE_FUSION_MUTE_THRESHOLD=0.7
    )
    config = factory.engine_config(cfg, factory.build_pipeline_config(cfg))
    assert config["fusion_mute_threshold"] == 0.7


def test_runtime_without_settings_reports_null_config():
    runtime = factory.PipelineRuntime(mode="mock", models={})
    assert runtime.describe()["config"] is None
