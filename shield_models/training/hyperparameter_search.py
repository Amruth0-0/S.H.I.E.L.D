"""
hyperparameter_search.py
========================
S.H.I.E.L.D. hyperparameter search entry point (toxicity classifier).

No hyperparameter search has been run for the released models: the
toxicity model used the defaults in ``shield_models/exported/toxicity_config.json``.
A real Optuna study needs the fine-tuning loop, which is not implemented in
this repository (see ``train_toxicity.py``), so the real entry point fails
with a clear error.

``--smoke-test`` only checks that the search space below can be sampled. It
evaluates no model and writes the sampled configurations to a temporary
directory.

Usage:
    python -m shield_models.training.hyperparameter_search --smoke-test
    python -m shield_models.training.hyperparameter_search --trials 20   # exits non-zero: not implemented
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from shield_models.training._smoke import (
    TrainingNotImplementedError,
    smoke_output_dir,
    write_smoke_result,
)

logger = logging.getLogger(__name__)

# Search space for the DistilBERT toxicity classifier.
SEARCH_SPACE: Dict[str, Any] = {
    "lr": (1e-5, 5e-5),            # log-uniform
    "batch_size": [16, 32],
    "warmup_ratio": (0.0, 0.1),
    "weight_decay": (0.0, 0.1),
    "dropout": (0.1, 0.3),
}


def sample_config(rng: random.Random) -> Dict[str, Any]:
    """Draw one configuration from ``SEARCH_SPACE``."""
    lo, hi = SEARCH_SPACE["lr"]
    return {
        "lr": lo * (hi / lo) ** rng.random(),
        "batch_size": rng.choice(SEARCH_SPACE["batch_size"]),
        "warmup_ratio": rng.uniform(*SEARCH_SPACE["warmup_ratio"]),
        "weight_decay": rng.uniform(*SEARCH_SPACE["weight_decay"]),
        "dropout": rng.uniform(*SEARCH_SPACE["dropout"]),
    }


class ToxicityHPO:
    """Hyperparameter search entry point for the toxicity classifier."""

    def __init__(self, n_trials: int = 10) -> None:
        self.n_trials = n_trials

    def run_search(self) -> Dict[str, Any]:
        """Run an Optuna study. Not implemented in this repository."""
        raise TrainingNotImplementedError(
            "Hyperparameter search is not implemented: it needs the toxicity fine-tuning loop, "
            "which is not in this repository. No tuned hyperparameters exist for the released models."
        )

    def smoke_test(self, n_samples: int = 3, out_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Sample ``n_samples`` configurations from the search space (no training)."""
        rng = random.Random(0)
        configs: List[Dict[str, Any]] = [sample_config(rng) for _ in range(n_samples)]
        path = write_smoke_result(
            smoke_output_dir(out_dir),
            "hpo_smoke_test.json",
            {"sampled_configs": configs, "evaluated": False},
        )
        logger.info("HPO smoke test wrote %s", path)
        return {"output_path": str(path), "sampled_configs": configs}


def main() -> None:
    parser = argparse.ArgumentParser(description="S.H.I.E.L.D. hyperparameter search entry point")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Sample the search space only; writes only to a temp dir.",
    )
    parser.add_argument("--trials", type=int, default=10, help="Number of Optuna trials.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    hpo = ToxicityHPO(n_trials=args.trials)

    if args.smoke_test:
        res = hpo.smoke_test()
        print(f"[SMOKE TEST] Search space sampled. Output (no models evaluated): {res['output_path']}")
        return

    try:
        hpo.run_search()
    except TrainingNotImplementedError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
