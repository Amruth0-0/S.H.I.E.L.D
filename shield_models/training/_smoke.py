"""
_smoke.py
=========
Shared guards for the training entry points.

The training scripts in this package are not the code that produced the
released models (see ``shield_models/exported/model_card.md`` for where each
model came from). They only offer:

- ``--smoke-test``: a tiny plumbing check on toy/random data. It writes a
  JSON marked ``"smoke_test": true`` to a fresh temporary directory and
  never to ``shield_models/exported``. Its numbers are not model metrics.
- the real entry point, which raises :class:`TrainingNotImplementedError`
  until a real, reproducible training run is implemented.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

EXPORTED_DIR = Path(__file__).resolve().parents[1] / "exported"

SMOKE_NOTE = (
    "SMOKE TEST ONLY: toy/random data, a few steps. "
    "These values are not model metrics and must not be reported."
)


class TrainingNotImplementedError(NotImplementedError):
    """Raised by a real training entry point that has not been implemented."""


def smoke_output_dir(base: Optional[Path] = None) -> Path:
    """Create a fresh temporary directory for smoke-test output.

    Raises:
        ValueError: if the directory would be inside ``shield_models/exported``.
    """
    out = Path(tempfile.mkdtemp(prefix="shield_smoke_", dir=base)).resolve()
    if out == EXPORTED_DIR or EXPORTED_DIR in out.parents:
        raise ValueError(f"Smoke tests must not write to {EXPORTED_DIR}")
    return out


def write_smoke_result(out_dir: Path, name: str, payload: Dict[str, Any]) -> Path:
    """Write a smoke-test result, marked as such, to ``out_dir/name``."""
    record = {"smoke_test": True, "note": SMOKE_NOTE, **payload}
    path = out_dir / name
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    return path
