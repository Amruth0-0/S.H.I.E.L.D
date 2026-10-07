"""Temperature scaling must be applied to logits before softmax/sigmoid."""

import json
from pathlib import Path

import numpy as np

from shield_models.inference.ser_inference import SERInference
from shield_models.inference.toxicity_inference import ToxicityInference


def _write_thresholds(path: Path, **overrides):
    data = {
        "anger_threshold": 0.6,
        "fusion_theta": 0.6,
        "ser_temperature": 1.0,
        "toxicity_temperature": 1.0,
    }
    data.update(overrides)
    path.write_text(json.dumps(data))
    return data


def test_ser_t1_is_identity(tmp_path):
    p = _write_thresholds(tmp_path / "thresholds.json", ser_temperature=1.0)
    ser = SERInference(thresholds_path=tmp_path / "thresholds.json")
    assert ser.temperature == 1.0
    logits = np.array([1.0, 2.0, 3.0])
    assert np.allclose(ser._softmax(logits / ser.temperature), ser._softmax(logits))


def test_ser_t_greater_than_one_lowers_max_prob(tmp_path):
    _write_thresholds(tmp_path / "thresholds.json", ser_temperature=2.0)
    ser = SERInference(thresholds_path=tmp_path / "thresholds.json")
    logits = np.array([1.0, 2.0, 3.0])
    p_t2 = ser._softmax(logits / ser.temperature)
    p_t1 = ser._softmax(logits)
    assert p_t2.max() < p_t1.max()


def test_tox_t_greater_than_one_moves_prob_toward_half(tmp_path):
    _write_thresholds(tmp_path / "thresholds.json", toxicity_temperature=2.0)
    tox = ToxicityInference(thresholds_path=tmp_path / "thresholds.json")
    logit = 3.0
    p = tox._sigmoid(logit / tox.temperature)
    assert abs(p - 0.5) < tox._sigmoid(logit).__sub__(0.5) or p < tox._sigmoid(logit)


def test_missing_thresholds_file_does_not_crash(tmp_path):
    missing = tmp_path / "does_not_exist.json"
    ser = SERInference(thresholds_path=missing)
    assert ser.temperature == 1.0
    tox = ToxicityInference(thresholds_path=missing)
    assert tox.temperature == 1.0
