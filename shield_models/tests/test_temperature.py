"""Temperature scaling must be applied to logits before softmax/sigmoid.

SER reads its calibrated temperature from the model metadata
(``ser_w2v_meta.json``); toxicity reads ``toxicity_temperature`` from
``thresholds.json`` with a T=1.0 fallback.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from shield_models.inference import EXPORTED_DIR, ModelUnavailableError
from shield_models.inference.ser_inference import DEFAULT_META_PATH, SERInference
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


def _ser_with_temperature(tmp_path: Path, temperature: float) -> SERInference:
    meta = json.loads(DEFAULT_META_PATH.read_text())
    meta["temperature"] = {"degraded": temperature}
    meta_path = tmp_path / "ser_meta.json"
    meta_path.write_text(json.dumps(meta))
    try:
        return SERInference(meta_path=meta_path)
    except ModelUnavailableError as exc:
        pytest.skip(f"SER model unavailable: {exc}")


def _toxicity(thresholds_path: Path) -> ToxicityInference:
    try:
        return ToxicityInference(thresholds_path=thresholds_path)
    except ModelUnavailableError as exc:
        pytest.skip(f"Toxicity model unavailable: {exc}")


def test_ser_uses_calibrated_temperature_from_metadata():
    meta = json.loads(DEFAULT_META_PATH.read_text())
    try:
        ser = SERInference()
    except ModelUnavailableError as exc:
        pytest.skip(f"SER model unavailable: {exc}")
    assert ser.temperature == pytest.approx(meta["temperature"][meta["anger_threshold_condition"]])
    clean = SERInference(temperature_condition="clean")
    assert clean.temperature == pytest.approx(meta["temperature"]["clean"])
    with pytest.raises(ValueError, match="Unknown temperature condition"):
        SERInference(temperature_condition="studio")


def test_ser_t1_is_identity(tmp_path):
    ser = _ser_with_temperature(tmp_path, 1.0)
    logits = np.array([1.0, 2.0, 3.0])
    assert np.allclose(ser._softmax(logits / ser.temperature), ser._softmax(logits))


def test_ser_t_greater_than_one_lowers_max_prob(tmp_path):
    ser = _ser_with_temperature(tmp_path, 2.0)
    logits = np.array([1.0, 2.0, 3.0])
    assert ser._softmax(logits / ser.temperature).max() < ser._softmax(logits).max()


def test_tox_t_greater_than_one_moves_prob_toward_half(tmp_path):
    _write_thresholds(tmp_path / "thresholds.json", toxicity_temperature=2.0)
    tox = _toxicity(tmp_path / "thresholds.json")
    logit = 3.0
    assert abs(tox._sigmoid(logit / tox.temperature) - 0.5) < abs(tox._sigmoid(logit) - 0.5)


def test_missing_thresholds_file_gives_identity_toxicity_temperature(tmp_path):
    tox = _toxicity(tmp_path / "does_not_exist.json")
    assert tox.temperature == 1.0


def test_default_thresholds_path_is_package_relative():
    assert (EXPORTED_DIR / "thresholds.json").is_absolute()
