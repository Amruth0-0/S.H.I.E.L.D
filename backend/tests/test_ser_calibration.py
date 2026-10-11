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

from app.config import Settings
from pipeline import factory

factory._ensure_shield_models_importable()
from shield_models.inference import ModelUnavailableError  # noqa: E402
from shield_models.inference.ser_inference import DEFAULT_META_PATH, SERInference  # noqa: E402

META = json.loads(DEFAULT_META_PATH.read_text())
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
