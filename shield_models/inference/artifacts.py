"""
artifacts.py
============
Location and validation of exported model artifacts.

All paths are resolved relative to this package (``Path(__file__)``), never
the current working directory, so the backend finds the same weights whether
it is started from the repository root or from ``backend/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
EXPORTED_DIR = PACKAGE_ROOT / "exported"

# Git LFS pointer files are ~130 bytes; anything this small is not a model.
_MIN_WEIGHTS_BYTES = 1024


class ModelUnavailableError(RuntimeError):
    """Raised when a model cannot be loaded (missing weights or dependencies).

    Inference wrappers raise this instead of silently degrading to a mock, so
    callers can surface the failure (e.g. via the backend ``/health`` check).
    """


def is_real_weights(path: Path) -> bool:
    """True when ``path`` exists and is larger than a Git LFS pointer."""
    return path.is_file() and path.stat().st_size > _MIN_WEIGHTS_BYTES


def require_weights(path: Path) -> Path:
    """Return ``path`` if it holds real weights, else raise ModelUnavailableError."""
    if not path.exists():
        raise ModelUnavailableError(f"Model weights not found: {path}")
    if not is_real_weights(path):
        raise ModelUnavailableError(
            f"Model weights at {path} look like a Git LFS pointer "
            f"({path.stat().st_size} bytes). Run `git lfs pull` to fetch them."
        )
    return path


def first_real_weights(candidates: Iterable[Path]) -> Path:
    """Return the first candidate holding real weights, else raise."""
    candidates = list(candidates)
    for path in candidates:
        if is_real_weights(path):
            return path
    names = ", ".join(str(p) for p in candidates)
    raise ModelUnavailableError(
        f"No usable model weights among: {names}. "
        "Missing files or Git LFS pointers — run `git lfs pull`."
    )
