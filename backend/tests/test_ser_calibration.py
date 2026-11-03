"""
tests/test_ser_calibration.py
─────────────────────────────
The live SER trigger compares P(angry|disgust|fearful) against
``anger_threshold``, which was tuned at one specific temperature.  Running
at any other temperature silently changes the trigger rate, so the backend
default must match the threshold's calibration condition (T = 1.0).
"""

from __future__ import annotations

import json

import pytest

from config.settings import Settings
from pipeline import factory

factory._ensure_shield_models_importable()
from shield_models.inference import ModelUnavailableError  # noqa: E402
from shield_models.inference.ser_inference import WHOLE_META_PATH, SERInference  # noqa: E402

META = json.loads(WHOLE_META_PATH.read_text())
DEFAULT_CONDITION = Settings.model_fields["PIPELINE_SER_TEMPERATURE"].default


def test_default_temperature_matches_anger_threshold_calibration():
    assert DEFAULT_CONDITION == META["anger_threshold_condition"] == "degraded"
    assert META["temperature"][DEFAULT_CONDITION] == pytest.approx(1.0)


def test_live_threshold_is_paired_with_the_long_analysis_window():
    """0.50 with 1.5 s windows is the live operating point (D14 validation, D15).

    The metadata's 0.40 was tuned on whole clips; at 0.5 s it fires on most
    calm speech. Changing one default without the other changes the trigger rate.
    """
    assert Settings.model_fields["PIPELINE_SER_AGGRESSION_THRESHOLD"].default == pytest.approx(0.50)
    assert Settings.model_fields["PIPELINE_SER_WINDOW_SECONDS"].default == pytest.approx(1.5)


def test_live_engine_runs_at_threshold_temperature():
    try:
        engine = SERInference(
            temperature_condition=DEFAULT_CONDITION,
            trigger_threshold=Settings.model_fields["PIPELINE_SER_AGGRESSION_THRESHOLD"].default,
        )
    except ModelUnavailableError as exc:
        pytest.skip(f"SER weights unavailable: {exc}")
    assert engine.temperature == pytest.approx(1.0)
    assert engine.trigger_threshold == pytest.approx(0.50)


def test_default_ser_model_is_the_binary_gate():
    """D24: the binary aggression gate is the default; "whole" (D15) and "short" (D17) stay selectable."""
    from pydantic import ValidationError

    assert Settings.model_fields["PIPELINE_SER_MODEL"].default == "binary"
    assert Settings(PIPELINE_SER_MODEL="whole").PIPELINE_SER_MODEL == "whole"
    assert Settings(PIPELINE_SER_MODEL="short").PIPELINE_SER_MODEL == "short"
    assert Settings(PIPELINE_SER_MODEL="binary").PIPELINE_SER_MODEL == "binary"
    with pytest.raises(ValidationError):
        Settings(PIPELINE_SER_MODEL="nope")


@pytest.mark.parametrize("variant", ["short", "whole", "binary"])
def test_factory_passes_ser_variant(monkeypatch, variant):
    import shield_models.inference.ser_inference as ser_mod
    import shield_models.inference.toxicity_inference as tox_mod
    from pathlib import Path

    seen = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.model_path = Path(f"ser_{kwargs['variant']}.onnx")
            self.temperature_condition, self.temperature, self.trigger_threshold = "degraded", 1.0, 0.6
            self.trigger_labels = ("aggressive",) if kwargs["variant"] == "binary" else ("angry",)

    def fail(*_args, **_kwargs):
        raise RuntimeError("not loaded in this test")

    monkeypatch.setattr(ser_mod, "SERInference", FakeEngine)
    monkeypatch.setattr(factory, "WhisperASRService", fail)
    monkeypatch.setattr(tox_mod, "ToxicityInference", fail)

    runtime = factory.build_real_runtime(Settings(PIPELINE_SER_MODEL=variant))
    try:
        assert seen["variant"] == variant
        assert runtime.models["ser"].detail.startswith(f"ser_{variant}.onnx")
        # D24: the binary head keeps its own validated threshold unless one is set explicitly
        assert seen["trigger_threshold"] == (None if variant == "binary" else pytest.approx(0.50))
    finally:
        runtime.executor.shutdown(wait=False)


def test_binary_head_threshold_comes_from_its_metadata_unless_set(monkeypatch):
    monkeypatch.delenv("PIPELINE_SER_AGGRESSION_THRESHOLD", raising=False)
    assert factory.ser_trigger_threshold(Settings(PIPELINE_SER_MODEL="binary")) is None
    assert factory.ser_trigger_threshold(
        Settings(PIPELINE_SER_MODEL="binary", PIPELINE_SER_AGGRESSION_THRESHOLD=0.7)) == pytest.approx(0.7)
    monkeypatch.setenv("PIPELINE_SER_AGGRESSION_THRESHOLD", "0.65")
    assert factory.ser_trigger_threshold(Settings(PIPELINE_SER_MODEL="binary")) == pytest.approx(0.65)
    assert factory.ser_trigger_threshold(Settings(PIPELINE_SER_MODEL="whole")) == pytest.approx(0.65)


def test_short_head_is_calibrated_like_the_live_default():
    """Switching PIPELINE_SER_MODEL alone keeps T = 1.0 at the "degraded" condition."""
    from shield_models.inference.ser_inference import SHORT_META_PATH

    short = json.loads(SHORT_META_PATH.read_text())
    assert short["labels"] == META["labels"]
    assert short["anger_threshold_condition"] == DEFAULT_CONDITION
    assert short["temperature"][DEFAULT_CONDITION] == pytest.approx(1.0)


def test_binary_head_window_comes_from_its_metadata_unless_set(monkeypatch):
    """D24: the binary head runs at the window it was validated with (1.0 s)."""
    from shield_models.inference.ser_inference import BINARY_META_PATH

    monkeypatch.delenv("PIPELINE_SER_WINDOW_SECONDS", raising=False)
    binary = json.loads(BINARY_META_PATH.read_text())
    assert factory.ser_window_seconds(Settings(PIPELINE_SER_MODEL="binary")) == binary["window_seconds"] == 1.0
    assert factory.ser_window_seconds(Settings(PIPELINE_SER_MODEL="whole")) == pytest.approx(1.5)
    assert factory.ser_window_seconds(
        Settings(PIPELINE_SER_MODEL="binary", PIPELINE_SER_WINDOW_SECONDS=2.0)) == pytest.approx(2.0)
    assert factory.build_pipeline_config(Settings()).ser_window_seconds == 1.0


def test_binary_meta_is_calibrated_like_the_live_default():
    """The binary gate keeps T = 1.0 at "degraded" and lists P(aggressive) as its trigger."""
    from shield_models.inference.ser_inference import BINARY_META_PATH

    binary = json.loads(BINARY_META_PATH.read_text())
    assert binary["labels"] == ["non_aggressive", "aggressive"]
    assert binary["trigger_labels"] == ["aggressive"]
    assert binary["anger_threshold_condition"] == DEFAULT_CONDITION
    assert binary["temperature"][DEFAULT_CONDITION] == pytest.approx(1.0)
    assert binary["anger_threshold"] == pytest.approx(0.85)
