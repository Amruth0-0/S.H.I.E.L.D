"""
hyperparameter_search.py
========================
S.H.I.E.L.D. Hyperparameter Optimization

Uses Optuna to systematically search over hyperparameter spaces for both the
SER and Toxicity models. Capped at 20 trials per model per the project spec.

Best configurations are persisted to:
    shield_models/exported/best_hparams_ser.json
    shield_models/exported/best_hparams_toxicity.json

Usage
-----
    # Search SER hyperparameters (20 trials, CNN+LSTM on MFCC)
    python -m shield_models.training.hyperparameter_search --target ser

    # Search Toxicity hyperparameters (20 trials, DistilBERT)
    python -m shield_models.training.hyperparameter_search --target toxicity

    # Both sequentially
    python -m shield_models.training.hyperparameter_search --target both

    # Quick dry-run (3 trials each, mock data)
    python -m shield_models.training.hyperparameter_search --target both --trials 3 --mock
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)

# ─── Sane defaults (shipped when HPO is skipped) ──────────────────────────────

SANE_DEFAULTS_SER: Dict = {
    "arch": "cnn_lstm",
    "feature_type": "mfcc",
    "lr": 1e-3,
    "batch_size": 32,
    "hidden_dim": 256,
    "dropout": 0.3,
    "epochs": 50,
    "patience": 10,
    "note": "Sane defaults — run hyperparameter_search.py for tuned values.",
}

SANE_DEFAULTS_TOXICITY: Dict = {
    "model_name": "distilbert-base-uncased",
    "lr": 2e-5,
    "batch_size": 32,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
    "dropout": 0.1,
    "epochs": 5,
    "patience": 3,
    "max_length": 128,
    "note": "Sane defaults — run hyperparameter_search.py for tuned values.",
}


# ─── SER HPO ──────────────────────────────────────────────────────────────────


def _ser_objective(trial, root: Path, mock: bool) -> float:
    """Optuna objective for SER. Returns validation accuracy."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("optuna required: pip install optuna") from exc

    from shield_models.training.train_ser import SERTrainer

    hparams = {
        "arch": trial.suggest_categorical("arch", ["cnn", "bilstm", "cnn_lstm"]),
        "feature_type": trial.suggest_categorical("feature_type", ["mfcc", "mel"]),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "hidden_dim": trial.suggest_categorical("hidden_dim", [128, 256, 512]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
    }

    trainer = SERTrainer(
        arch=hparams["arch"],
        feature_type=hparams["feature_type"],
        lr=hparams["lr"],
        batch_size=hparams["batch_size"],
        hidden_dim=hparams["hidden_dim"],
        dropout=hparams["dropout"],
        epochs=5 if mock else 20,   # short epochs during HPO
        patience=5,
        root=root,
    )
    results = trainer.train(mock=mock)
    return results["best_val_accuracy"]


def search_ser(
    n_trials: int = 20,
    root: Path = Path("."),
    mock: bool = False,
) -> Dict:
    """Run Optuna hyperparameter search for SER.

    Args:
        n_trials: Number of Optuna trials. Capped at 20 per project spec.
        root: Project root directory.
        mock: Use synthetic data.

    Returns:
        Best hyperparameter configuration dictionary.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError as exc:
        logger.warning(
            "optuna not installed. Returning sane defaults. "
            "Install with: pip install optuna"
        )
        return SANE_DEFAULTS_SER

    n_trials = min(n_trials, 20)
    logger.info("Starting SER HPO — %d trials (mock=%s)", n_trials, mock)

    study = optuna.create_study(
        direction="maximize",
        study_name="shield_ser_hpo",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(
        lambda trial: _ser_objective(trial, root, mock),
        n_trials=n_trials,
        show_progress_bar=False,
    )

    best = study.best_params.copy()
    best["best_val_accuracy"] = study.best_value
    best["n_trials"] = n_trials
    best["note"] = "Tuned by Optuna HPO."

    # Merge untuned keys from sane defaults
    for k, v in SANE_DEFAULTS_SER.items():
        best.setdefault(k, v)

    logger.info(
        "SER HPO complete — best val_acc=%.4f  params=%s",
        study.best_value, study.best_params,
    )
    return best


# ─── Toxicity HPO ─────────────────────────────────────────────────────────────


def _toxicity_objective(trial, root: Path, mock: bool) -> float:
    """Optuna objective for Toxicity. Returns validation macro F1."""
    from shield_models.training.train_toxicity import ToxicityTrainer

    hparams = {
        "lr": trial.suggest_float("lr", 1e-5, 5e-5, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.1),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
        "dropout": trial.suggest_float("dropout", 0.05, 0.3),
    }

    trainer = ToxicityTrainer(
        model_name="distilbert-base-uncased",
        lr=hparams["lr"],
        batch_size=hparams["batch_size"],
        warmup_ratio=hparams["warmup_ratio"],
        weight_decay=hparams["weight_decay"],
        dropout=hparams["dropout"],
        epochs=2 if mock else 3,   # short during HPO
        patience=2,
        root=root,
    )
    results = trainer.train(mock=mock)
    return results["best_val_f1"]


def search_toxicity(
    n_trials: int = 20,
    root: Path = Path("."),
    mock: bool = False,
) -> Dict:
    """Run Optuna hyperparameter search for the Toxicity model.

    Args:
        n_trials: Number of Optuna trials. Capped at 20 per project spec.
        root: Project root directory.
        mock: Use synthetic data.

    Returns:
        Best hyperparameter configuration dictionary.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        logger.warning(
            "optuna not installed. Returning sane defaults. "
            "Install with: pip install optuna"
        )
        return SANE_DEFAULTS_TOXICITY

    n_trials = min(n_trials, 20)
    logger.info("Starting Toxicity HPO — %d trials (mock=%s)", n_trials, mock)

    study = optuna.create_study(
        direction="maximize",
        study_name="shield_toxicity_hpo",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(
        lambda trial: _toxicity_objective(trial, root, mock),
        n_trials=n_trials,
        show_progress_bar=False,
    )

    best = study.best_params.copy()
    best["best_val_f1_macro"] = study.best_value
    best["n_trials"] = n_trials
    best["note"] = "Tuned by Optuna HPO."

    for k, v in SANE_DEFAULTS_TOXICITY.items():
        best.setdefault(k, v)

    logger.info(
        "Toxicity HPO complete — best val_f1=%.4f  params=%s",
        study.best_value, study.best_params,
    )
    return best


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S.H.I.E.L.D. Hyperparameter Search (Optuna)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--target", default="both",
                        choices=["ser", "toxicity", "both"],
                        help="Which model to tune.")
    parser.add_argument("--trials", type=int, default=20,
                        help="Number of Optuna trials per model (max 20).")
    parser.add_argument("--root", default=".", help="Project root directory.")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock data for fast smoke-testing.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    root = Path(args.root)
    exported_dir = root / "shield_models/exported"
    exported_dir.mkdir(parents=True, exist_ok=True)

    if args.target in ("ser", "both"):
        ser_cfg = search_ser(n_trials=args.trials, root=root, mock=args.mock)
        out_path = exported_dir / "best_hparams_ser.json"
        with open(out_path, "w") as f:
            json.dump(ser_cfg, f, indent=2)
        print(f"\n[SER HPO] Best config saved → {out_path}")
        print(json.dumps({k: v for k, v in ser_cfg.items() if k != "note"}, indent=2))

    if args.target in ("toxicity", "both"):
        tox_cfg = search_toxicity(n_trials=args.trials, root=root, mock=args.mock)
        out_path = exported_dir / "best_hparams_toxicity.json"
        with open(out_path, "w") as f:
            json.dump(tox_cfg, f, indent=2)
        print(f"\n[Toxicity HPO] Best config saved → {out_path}")
        print(json.dumps({k: v for k, v in tox_cfg.items() if k != "note"}, indent=2))


if __name__ == "__main__":
    main()
