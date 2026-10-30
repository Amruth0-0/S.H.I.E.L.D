"""PIPELINE_TOXICITY_MODEL selects the toxicity model variant the factory loads."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config.settings import Settings
from pipeline import factory

factory._ensure_shield_models_importable()


def _fail(*_args, **_kwargs):
    raise RuntimeError("not loaded in this test")


@pytest.mark.parametrize("variant", ["spoken", "spoken_v2", "jigsaw"])
def test_factory_passes_toxicity_variant(monkeypatch, variant):
    import shield_models.inference.ser_inference as ser_mod
    import shield_models.inference.toxicity_inference as tox_mod

    seen = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.model_path = Path(f"toxicity_{kwargs['variant']}.onnx")

    monkeypatch.setattr(ser_mod, "SERInference", _fail)
    monkeypatch.setattr(factory, "WhisperASRService", _fail)
    monkeypatch.setattr(tox_mod, "ToxicityInference", FakeEngine)

    runtime = factory.build_real_runtime(Settings(PIPELINE_TOXICITY_MODEL=variant))
    try:
        assert seen["variant"] == variant
        assert runtime.models["toxicity"].loaded
        assert runtime.models["toxicity"].detail == f"toxicity_{variant}.onnx"
    finally:
        runtime.executor.shutdown(wait=False)


def test_default_variant_is_spoken_and_unknown_rejected():
    assert Settings().PIPELINE_TOXICITY_MODEL == "spoken"
    with pytest.raises(ValidationError):
        Settings(PIPELINE_TOXICITY_MODEL="nope")
