"""
Tests for the training entry points.

The toxicity entry points must fail clearly (they are not implemented), the
SER CLI must refuse to run without a manifest, and the smoke tests must write
only to a temporary directory, never to ``shield_models/exported``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from shield_models.training._smoke import (
    EXPORTED_DIR,
    TrainingNotImplementedError,
    smoke_output_dir,
)
from shield_models.training.hyperparameter_search import ToxicityHPO
from shield_models.training.train_ser import SERTrainer
from shield_models.training.train_toxicity import ToxicityTrainer

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULES = [
    "shield_models.training.train_toxicity",
    "shield_models.training.hyperparameter_search",
]


def _exported_snapshot() -> dict:
    return {p.name: p.stat().st_mtime_ns for p in EXPORTED_DIR.iterdir()}


@pytest.mark.parametrize("call", [
    lambda: ToxicityTrainer().train(),
    lambda: ToxicityHPO().run_search(),
])
def test_real_entry_points_raise(call):
    with pytest.raises(TrainingNotImplementedError):
        call()


@pytest.mark.parametrize("module", MODULES)
def test_cli_without_smoke_flag_exits_nonzero(module):
    proc = subprocess.run(
        [sys.executable, "-m", module],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2
    assert "not implemented" in proc.stderr


def test_ser_cli_requires_manifest():
    proc = subprocess.run(
        [sys.executable, "-m", "shield_models.training.train_ser"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2
    assert "--manifest is required" in proc.stderr


def test_smoke_output_dir_refuses_exported():
    with pytest.raises(ValueError):
        smoke_output_dir(EXPORTED_DIR)


@pytest.mark.parametrize("run", [
    lambda d: SERTrainer().smoke_test(out_dir=d),
    lambda d: ToxicityTrainer().smoke_test(out_dir=d),
    lambda d: ToxicityHPO().smoke_test(out_dir=d),
])
def test_smoke_tests_write_only_to_temp_dir(run, tmp_path):
    pytest.importorskip("torch")
    before = _exported_snapshot()
    res = run(tmp_path)
    out = Path(res["output_path"])

    assert tmp_path in out.parents
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["smoke_test"] is True
    assert "accuracy" not in json.dumps(record)
    assert _exported_snapshot() == before
