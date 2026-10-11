"""
test_inference_wrappers.py
==========================
Contract tests for the production inference wrappers:

- artifact paths resolve relative to the package, not the CWD;
- missing weights / Git LFS pointers raise ModelUnavailableError (no mock mode);
- SER loads the single-file ONNX (int8, fp32 fallback) and runs at the
  temperature its anger_threshold was calibrated at;
- the SER trigger is emotion-aware (angry/disgust/fearful), not "any emotion".
"""

import json

import numpy as np
import pytest

from shield_models.inference import EXPORTED_DIR, ModelUnavailableError, SERInference, ToxicityInference
from shield_models.inference.artifacts import PACKAGE_ROOT, require_weights
from shield_models.inference.ser_inference import (
    SHORT_META_PATH,
    SHORT_MODEL_PATH,
    WHOLE_FALLBACK_PATH,
    WHOLE_META_PATH,
    WHOLE_MODEL_PATH,
    MIN_SAMPLES,
    TRIGGER_EMOTIONS,
)


@pytest.fixture(scope="module")
def ser_engine():
    try:
        return SERInference()
    except ModelUnavailableError as exc:
        pytest.skip(f"SER model unavailable: {exc}")


def _logits(engine, **values):
    logits = np.zeros(len(engine.emotions))
    for label, value in values.items():
        logits[engine.emotions.index(label)] = value
    return logits


def test_artifact_paths_are_package_relative():
    assert EXPORTED_DIR.is_absolute()
    assert EXPORTED_DIR == PACKAGE_ROOT / "exported"
    assert SHORT_MODEL_PATH.parent == WHOLE_MODEL_PATH.parent == WHOLE_FALLBACK_PATH.parent == EXPORTED_DIR
    assert SHORT_MODEL_PATH.name == "ser_w2v_short_full_int8.onnx"
    assert WHOLE_MODEL_PATH.name == "ser_w2v_full_int8.onnx"


def test_engine_loads_from_any_working_directory(tmp_path, monkeypatch, ser_engine):
    monkeypatch.chdir(tmp_path)
    engine = SERInference()
    assert engine.model_path == WHOLE_MODEL_PATH
    assert engine.variant == "whole"


def test_short_variant_loads_its_own_weights_and_metadata():
    try:
        engine = SERInference(variant="short")
    except ModelUnavailableError as exc:
        pytest.skip(f"short SER model unavailable: {exc}")
    meta = json.loads(SHORT_META_PATH.read_text())
    assert engine.model_path == SHORT_MODEL_PATH
    assert engine.trigger_threshold == pytest.approx(meta["anger_threshold"])
    assert engine.temperature == pytest.approx(meta["temperature"]["degraded"]) == 1.0


def test_whole_variant_falls_back_to_fp32_when_int8_is_an_lfs_pointer(tmp_path, monkeypatch):
    pointer = tmp_path / "ser_w2v_full_int8.onnx"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
    monkeypatch.setattr("shield_models.inference.ser_inference.WHOLE_MODEL_PATH", pointer)
    try:
        engine = SERInference(variant="whole")
    except ModelUnavailableError as exc:
        pytest.skip(f"whole SER fp32 model unavailable: {exc}")
    assert engine.model_path == WHOLE_FALLBACK_PATH


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="Unknown SER model variant"):
        SERInference(variant="nope")


def test_lfs_pointer_is_rejected(tmp_path):
    pointer = tmp_path / "model.onnx"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
    with pytest.raises(ModelUnavailableError, match="git lfs pull"):
        require_weights(pointer)
    with pytest.raises(ModelUnavailableError):
        SERInference(model_path=pointer)
    with pytest.raises(ModelUnavailableError):
        ToxicityInference(model_path=pointer)


def test_missing_weights_raise_instead_of_mocking(tmp_path, monkeypatch):
    with pytest.raises(ModelUnavailableError, match="not found"):
        SERInference(model_path=tmp_path / "absent.onnx")
    monkeypatch.setattr("shield_models.inference.ser_inference.SHORT_MODEL_PATH", tmp_path / "a.onnx")
    monkeypatch.setattr("shield_models.inference.ser_inference.WHOLE_MODEL_PATH", tmp_path / "b.onnx")
    monkeypatch.setattr("shield_models.inference.ser_inference.WHOLE_FALLBACK_PATH", tmp_path / "c.onnx")
    with pytest.raises(ModelUnavailableError, match="git lfs pull"):
        SERInference()
    with pytest.raises(ModelUnavailableError, match="git lfs pull"):
        SERInference(variant="short")


def test_ser_uses_calibrated_metadata(ser_engine):
    meta = json.loads(WHOLE_META_PATH.read_text())
    assert ser_engine.trigger_threshold == pytest.approx(meta["anger_threshold"])
    # Default temperature is the condition the threshold was tuned at (T = 1.0).
    assert ser_engine.temperature_condition == meta["anger_threshold_condition"] == "degraded"
    assert ser_engine.temperature == pytest.approx(meta["temperature"]["degraded"]) == 1.0


def test_trigger_is_emotion_aware(ser_engine):
    """A confident non-aggressive emotion must not trigger; aggression must."""
    calm = ser_engine.predict_logits(_logits(ser_engine, happy=5.0))
    assert calm["emotion"] == "happy" and calm["confidence"] >= 0.9
    assert calm["trigger_flag"] is False

    aggressive = ser_engine.predict_logits(_logits(ser_engine, neutral=2.0, disgust=1.8, angry=1.0))
    assert aggressive["emotion"] == "neutral"  # top-1 is not aggressive …
    assert aggressive["trigger_emotion"] == "disgust"  # … but the aggression mass is
    assert aggressive["trigger_flag"] is (aggressive["trigger_score"] >= ser_engine.trigger_threshold)
    assert aggressive["trigger_score"] == pytest.approx(
        max(aggressive["scores"][e] for e in TRIGGER_EMOTIONS), abs=1e-4
    )
    assert ser_engine.predict_logits(_logits(ser_engine, angry=3.0))["trigger_flag"] is True


def test_predict_runs_onnx_on_raw_audio_and_accepts_int16(ser_engine):
    rng = np.random.default_rng(0)
    pcm = (rng.standard_normal(8000) * 3000).astype(np.int16)
    result = ser_engine.predict(pcm)
    assert set(result["scores"]) == set(ser_engine.emotions)
    assert sum(result["scores"].values()) == pytest.approx(1.0, abs=1e-3)
    assert result["latency_ms"] > 0
    assert ser_engine.predict(pcm.astype(np.float32) / 32768.0)["scores"] == result["scores"]


def test_predict_rejects_bad_input(ser_engine):
    with pytest.raises(ValueError):
        ser_engine.predict(np.zeros((2, 8000), dtype=np.float32))
    with pytest.raises(ValueError, match="needs >="):
        ser_engine.predict(np.zeros(MIN_SAMPLES - 1, dtype=np.float32))
    with pytest.raises(ValueError, match="16000 Hz"):
        ser_engine.predict(np.zeros(8000, dtype=np.float32), sample_rate=8000)
    with pytest.raises(RuntimeError, match="non-finite"):
        ser_engine.predict_logits(_logits(ser_engine, angry=np.nan))


def test_toxicity_has_no_substring_keyword_matching():
    """The old mock flagged 'skill' because it contains 'kil'."""
    try:
        engine = ToxicityInference()
    except ModelUnavailableError as exc:
        pytest.skip(f"Toxicity model unavailable: {exc}")
    assert engine.predict("That was a great skill shot, well played!")["censor_flag"] is False
    assert engine.predict("I will kill you")["censor_flag"] is True
