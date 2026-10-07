"""
test_inference_wrappers.py
==========================
Contract tests for the production inference wrappers:

- artifact paths resolve relative to the package, not the CWD;
- missing weights / Git LFS pointers raise ModelUnavailableError (no mock mode);
- the SER trigger is emotion-aware (angry/disgust/fearful), not "any emotion".
"""

import numpy as np
import pytest

from shield_models.inference import EXPORTED_DIR, ModelUnavailableError, SERInference, ToxicityInference
from shield_models.inference.artifacts import PACKAGE_ROOT, require_weights
from shield_models.inference.ser_inference import DEFAULT_MODEL_PATH, TRIGGER_EMOTIONS


class FixedExtractor:
    """Feature-extractor stand-in returning a preset embedding."""

    def __init__(self, embedding=None):
        self.embedding = embedding

    def __call__(self, waveform, sample_rate):
        return self.embedding


@pytest.fixture
def ser_engine():
    try:
        return SERInference(feature_extractor=FixedExtractor())
    except ModelUnavailableError as exc:
        pytest.skip(f"SER head unavailable: {exc}")


def _random_embeddings(n, seed=0):
    mean = np.load(EXPORTED_DIR / "ser_w2v_norm_mean.npy").reshape(-1)
    std = np.load(EXPORTED_DIR / "ser_w2v_norm_std.npy").reshape(-1)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield (mean + std * rng.standard_normal(mean.shape[0])).astype(np.float32)


def test_artifact_paths_are_package_relative():
    assert EXPORTED_DIR.is_absolute()
    assert EXPORTED_DIR == PACKAGE_ROOT / "exported"
    assert DEFAULT_MODEL_PATH.parent == EXPORTED_DIR


def test_engine_loads_from_any_working_directory(tmp_path, monkeypatch, ser_engine):
    monkeypatch.chdir(tmp_path)
    engine = SERInference(feature_extractor=FixedExtractor())
    assert engine.model_path == DEFAULT_MODEL_PATH


def test_lfs_pointer_is_rejected(tmp_path):
    pointer = tmp_path / "model.onnx"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
    with pytest.raises(ModelUnavailableError, match="git lfs pull"):
        require_weights(pointer)
    with pytest.raises(ModelUnavailableError):
        SERInference(model_path=pointer, feature_extractor=FixedExtractor())
    with pytest.raises(ModelUnavailableError):
        ToxicityInference(model_path=pointer)


def test_missing_weights_raise_instead_of_mocking(tmp_path):
    with pytest.raises(ModelUnavailableError, match="not found"):
        SERInference(model_path=tmp_path / "absent.onnx", feature_extractor=FixedExtractor())


def test_ser_uses_calibrated_metadata(ser_engine):
    assert ser_engine.trigger_threshold == pytest.approx(ser_engine.meta["anger_threshold"])
    assert ser_engine.temperature == pytest.approx(ser_engine.meta["temperature"]["clean"])
    assert ser_engine.embedding_dim == 1536


def test_trigger_is_emotion_aware(ser_engine):
    """A confident non-aggressive emotion must not trigger; aggression must."""
    confident_calm = aggressive = None
    for emb in _random_embeddings(5000):
        r = ser_engine.predict_embedding(emb)
        if (confident_calm is None and r["emotion"] not in TRIGGER_EMOTIONS
                and r["confidence"] >= 0.6 and r["trigger_score"] < ser_engine.trigger_threshold):
            confident_calm = r
        if aggressive is None and r["trigger_score"] >= ser_engine.trigger_threshold:
            aggressive = r
        if confident_calm and aggressive:
            break
    assert confident_calm is not None and aggressive is not None

    assert confident_calm["trigger_flag"] is False
    assert aggressive["trigger_flag"] is True
    assert aggressive["trigger_emotion"] in TRIGGER_EMOTIONS
    assert aggressive["trigger_score"] == pytest.approx(
        max(aggressive["scores"][e] for e in TRIGGER_EMOTIONS), abs=1e-4
    )


def test_predict_runs_extractor_and_accepts_int16(ser_engine):
    ser_engine._feature_extractor = FixedExtractor(next(_random_embeddings(1)))
    result = ser_engine.predict(np.zeros(8000, dtype=np.int16))
    assert set(result["scores"]) == set(ser_engine.emotions)
    assert sum(result["scores"].values()) == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(ValueError):
        ser_engine.predict(np.zeros((2, 8000), dtype=np.float32))


def test_toxicity_has_no_substring_keyword_matching():
    """The old mock flagged 'skill' because it contains 'kil'."""
    try:
        engine = ToxicityInference()
    except ModelUnavailableError as exc:
        pytest.skip(f"Toxicity model unavailable: {exc}")
    assert engine.predict("That was a great skill shot, well played!")["censor_flag"] is False
    assert engine.predict("I will kill you")["censor_flag"] is True
