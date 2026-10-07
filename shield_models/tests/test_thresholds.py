"""Tests for shield_models.pipeline.thresholds (thresholds.json loader)."""

import json

from shield_models.pipeline.thresholds import (
    DEFAULT_FUSION_THETA,
    DEFAULT_SER_TEMPERATURE,
    DEFAULT_TOXICITY_TEMPERATURE,
    default_thresholds,
    load_thresholds,
)


def test_missing_file_falls_back_to_defaults(tmp_path):
    result = load_thresholds(tmp_path / "thresholds.json")
    assert result == default_thresholds()
    # T=1.0 fallback: temperature scaling must be the identity transform.
    assert result["ser_temperature"] == 1.0
    assert result["toxicity_temperature"] == 1.0


def test_valid_file_values_are_used(tmp_path):
    p = tmp_path / "thresholds.json"
    p.write_text(json.dumps({
        "anger_threshold": 0.62,
        "fusion_theta": 0.58,
        "ser_temperature": 1.2,
        "toxicity_temperature": 0.9,
    }))
    result = load_thresholds(p)
    assert result["anger_threshold"] == 0.62
    assert result["fusion_theta"] == 0.58
    assert result["ser_temperature"] == 1.2
    assert result["toxicity_temperature"] == 0.9


def test_partial_file_fills_defaults_and_keeps_t1_for_missing(tmp_path):
    p = tmp_path / "thresholds.json"
    p.write_text(json.dumps({"anger_threshold": 0.55}))
    result = load_thresholds(p)
    assert result["anger_threshold"] == 0.55
    assert result["fusion_theta"] == DEFAULT_FUSION_THETA
    assert result["ser_temperature"] == DEFAULT_SER_TEMPERATURE == 1.0
    assert result["toxicity_temperature"] == DEFAULT_TOXICITY_TEMPERATURE == 1.0


def test_invalid_json_falls_back(tmp_path):
    p = tmp_path / "thresholds.json"
    p.write_text("{not json")
    assert load_thresholds(p) == default_thresholds()


def test_loader_does_not_create_file(tmp_path):
    p = tmp_path / "thresholds.json"
    load_thresholds(p)
    assert not p.exists()
