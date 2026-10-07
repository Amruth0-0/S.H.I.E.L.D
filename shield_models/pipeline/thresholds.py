"""
thresholds.py
─────────────
Loader for the calibrated pipeline thresholds artifact (``thresholds.json``).

The artifact is produced by the (Phase 2) threshold-calibration step and has
the shape recovered from the calibration pipeline contract::

    {
        "anger_threshold": 0.65,
        "fusion_theta": 0.60,
        "ser_temperature": 1.23,
        "toxicity_temperature": 0.87
    }

If the file is missing or unreadable, the loader falls back to safe
defaults — crucially temperature scaling defaults to the identity
transform (``T = 1.0``), which leaves the model outputs unchanged.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Union

logger = logging.getLogger(__name__)

DEFAULT_ANGER_THRESHOLD: float = 0.7
DEFAULT_FUSION_THETA: float = 0.65
DEFAULT_SER_TEMPERATURE: float = 1.0
DEFAULT_TOXICITY_TEMPERATURE: float = 1.0

_KEYS = (
    "anger_threshold",
    "fusion_theta",
    "ser_temperature",
    "toxicity_temperature",
)


def default_thresholds() -> Dict[str, float]:
    """Return the built-in fallback threshold set (T = 1.0)."""
    return {
        "anger_threshold": DEFAULT_ANGER_THRESHOLD,
        "fusion_theta": DEFAULT_FUSION_THETA,
        "ser_temperature": DEFAULT_SER_TEMPERATURE,
        "toxicity_temperature": DEFAULT_TOXICITY_TEMPERATURE,
    }


def load_thresholds(path: Union[str, Path]) -> Dict[str, float]:
    """Load ``thresholds.json`` from *path*.

    Missing file, unreadable JSON, or non-dict content falls back to
    :func:`default_thresholds`.  Any missing individual key falls back to
    its default — so ``ser_temperature``/``toxicity_temperature`` default
    to the identity temperature ``T = 1.0``.

    The loader never fabricates or writes a ``thresholds.json`` file; it
    only reads one that calibration has already produced.
    """
    path = Path(path)
    if not path.exists():
        logger.warning(
            "thresholds.json not found at %s — falling back to defaults (T=1.0).",
            path,
        )
        return default_thresholds()

    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "Could not parse %s (%s) — falling back to defaults (T=1.0).",
            path,
            exc,
        )
        return default_thresholds()

    if not isinstance(data, dict):
        logger.warning("%s is not a JSON object — falling back to defaults.", path)
        return default_thresholds()

    merged = default_thresholds()
    for key in _KEYS:
        if key in data:
            try:
                merged[key] = float(data[key])
            except (TypeError, ValueError):
                logger.warning("Invalid value for %r in %s — using default.", key, path)
    return merged
