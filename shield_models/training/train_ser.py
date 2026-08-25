"""
train_ser.py
============
S.H.I.E.L.D. Speech Emotion Recognition — Training Script

Trains one of the three SER architectures (CNN, BiLSTM, CNN+LSTM) on
RAVDESS and TESS features produced by the Issue #1 preprocessing pipeline.

Usage
-----
    # Train default CNN+LSTM on MFCC features for 50 epochs
    python -m shield_models.training.train_ser

    # Train BiLSTM on Mel features, custom hyperparameters
    python -m shield_models.training.train_ser \\
        --arch bilstm \\
        --feature-type mel \\
        --epochs 100 \\
        --lr 1e-3 \\
        --batch-size 32

    # Quick smoke-test on mock data (no real dataset needed)
    python -m shield_models.training.train_ser --mock --epochs 2

Outputs
-------
    shield_models/exported/best_ser_model.pt      — Best checkpoint (val accuracy)
    shield_models/exported/ser_training_log.json  — Per-epoch metrics
    shield_models/exported/ser_evaluation.json    — Final test set report
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ─── Emotion label constants ───────────────────────────────────────────────────
EMOTION_LABELS = [
    "neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised"
]
NUM_CLASSES = 7


# ─── Metrics ──────────────────────────────────────────────────────────────────

def _compute_metrics(
    all_preds: List[int],
    all_labels: List[int],
) -> Dict[str, float]:
    """Compute accuracy, per-class precision/recall/F1, and macro averages."""
    try:
        from sklearn.metrics import (
            accuracy_score,
            precision_recall_fscore_support,
            confusion_matrix,
        )
    except ImportError as exc:
        raise ImportError("scikit-learn required: pip install scikit-learn") from exc

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))
    return {
        "accuracy": float(acc),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": cm.tolist(),
    }


# ─── Training loop ────────────────────────────────────────────────────────────


class SERTrainer:
    """Manages the complete SER training lifecycle.

    Args:
        arch: Model architecture — ``'cnn'``, ``'bilstm'``, or ``'cnn_lstm'``.
        feature_type: Feature type consumed — ``'mfcc'``, ``'mel'``, or ``'chroma'``.
        epochs: Maximum training epochs.
        lr: Initial learning rate.
        batch_size: Training batch size.
        hidden_dim: Hidden dimension for the model.
        dropout: Dropout rate.
        patience: Early stopping patience (epochs without val improvement).
        seed: Random seed for reproducibility.
        root: Project root directory.
        device: PyTorch device string. Auto-detected if ``None``.
    """

    def __init__(
        self,
        arch: str = "cnn_lstm",
        feature_type: str = "mfcc",
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 32,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        patience: int = 10,
        seed: int = 42,
        root: str | Path = ".",
        device: Optional[str] = None,
    ) -> None:
        import torch
        self.arch = arch
        self.feature_type = feature_type
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.patience = patience
        self.seed = seed
        self.root = Path(root)
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(seed)
        np.random.seed(seed)
        logger.info("SERTrainer — arch=%s  feature=%s  device=%s", arch, feature_type, self.device)

    # ── Mock data ─────────────────────────────────────────────────────────────

    def _make_mock_loaders(self) -> Tuple:
        """Generate in-memory mock loaders for smoke-testing without real data."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        n_frames = 94
        n_features = {"mfcc": 39, "mel": 128, "chroma": 12}[self.feature_type]
        n_train, n_val, n_test = 140, 30, 30

        def _make(n):
            x = torch.randn(n, n_features, n_frames)
            y = torch.randint(0, NUM_CLASSES, (n,))
            return DataLoader(TensorDataset(x, y), batch_size=self.batch_size, shuffle=True)

        logger.info("Using MOCK data — real dataset not loaded")
        return _make(n_train), _make(n_val), _make(n_test)

    # ── Real data ─────────────────────────────────────────────────────────────

    def _make_real_loaders(self) -> Tuple:
        """Load RAVDESS + TESS features from datasets/features/ via ShieldDataLoader."""
        from shield_models.data.dataloader import ShieldDataLoader
        from shield_models.preprocessing.dataset_manager import DatasetManager

        manager = DatasetManager(root=self.root)
        try:
            manifest = manager.load_manifest("audio_manifest")
        except FileNotFoundError:
            raise FileNotFoundError(
                "Audio manifest not found. Run the preprocessing pipeline first:\n"
                "  python -m shield_models.preprocessing.dataset_manager --generate-mock --process-all"
            )

        features_root = self.root / "datasets/features"
        loaders = {}
        for split in ("train", "val", "test"):
            loaders[split] = ShieldDataLoader.get_audio_loader(
                manifest=manifest,
                feature_type=self.feature_type,
                features_root=features_root,
                split=split,
                batch_size=self.batch_size,
                shuffle=(split == "train"),
                augment=(split == "train"),
                balance_classes=(split == "train"),
            )
        return loaders["train"], loaders["val"], loaders["test"]

    # ── Class weights ─────────────────────────────────────────────────────────

    def _get_class_weights(self, loader) -> "torch.Tensor":
        import torch
        label_counts = np.zeros(NUM_CLASSES, dtype=np.float32)
        for batch in loader:
            labels = batch[1] if isinstance(batch, (list, tuple)) else batch["label"]
            for lbl in labels.numpy():
                label_counts[int(lbl)] += 1
        # Avoid division by zero for unseen classes
        label_counts = np.where(label_counts == 0, 1, label_counts)
        weights = label_counts.sum() / (NUM_CLASSES * label_counts)
        return torch.tensor(weights, dtype=torch.float32).to(self.device)

    # ── Main train method ─────────────────────────────────────────────────────

    def train(self, mock: bool = False) -> Dict:
        """Run the full training pipeline.

        Args:
            mock: If True, use synthetic data instead of real datasets.

        Returns:
            Dictionary containing ``'best_val_accuracy'``, ``'test_metrics'``,
            ``'training_log'``, and ``'checkpoint_path'``.
        """
        import torch
        import torch.nn as nn
        from shield_models.training.ser_model import build_ser_model

        # ── Data ──────────────────────────────────────────────────────────────
        if mock:
            train_loader, val_loader, test_loader = self._make_mock_loaders()
            n_features = {"mfcc": 39, "mel": 128, "chroma": 12}[self.feature_type]
        else:
            train_loader, val_loader, test_loader = self._make_real_loaders()
            # Infer feature dim from first batch
            batch = next(iter(train_loader))
            feats = batch[0] if isinstance(batch, (list, tuple)) else batch["feature"]
            n_features = feats.shape[1]

        # ── Model ─────────────────────────────────────────────────────────────
        model = build_ser_model(
            arch=self.arch,
            n_features=n_features,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self.device)

        # ── Loss ──────────────────────────────────────────────────────────────
        class_weights = self._get_class_weights(train_loader)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        # ── Optimizer + Scheduler ─────────────────────────────────────────────
        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=1e-6
        )

        # ── Output directory ──────────────────────────────────────────────────
        exported_dir = self.root / "shield_models/exported"
        exported_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = exported_dir / "best_ser_model.pt"

        # ── Training loop ─────────────────────────────────────────────────────
        best_val_acc = 0.0
        epochs_no_improve = 0
        training_log: List[Dict] = []

        for epoch in range(1, self.epochs + 1):
            # — Train phase —
            model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0
            for batch in train_loader:
                if isinstance(batch, (list, tuple)):
                    feats, labels = batch[0].to(self.device), batch[1].to(self.device)
                else:
                    feats = batch["feature"].to(self.device)
                    labels = batch["label"].to(self.device)

                optimizer.zero_grad()
                logits = model(feats)
                loss = criterion(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss += loss.item() * feats.size(0)
                train_correct += (logits.argmax(dim=-1) == labels).sum().item()
                train_total += feats.size(0)

            train_acc = train_correct / max(train_total, 1)
            avg_train_loss = train_loss / max(train_total, 1)

            # — Validation phase —
            model.eval()
            val_correct, val_total = 0, 0
            with torch.no_grad():
                for batch in val_loader:
                    if isinstance(batch, (list, tuple)):
                        feats, labels = batch[0].to(self.device), batch[1].to(self.device)
                    else:
                        feats = batch["feature"].to(self.device)
                        labels = batch["label"].to(self.device)
                    preds = model(feats).argmax(dim=-1)
                    val_correct += (preds == labels).sum().item()
                    val_total += feats.size(0)

            val_acc = val_correct / max(val_total, 1)
            scheduler.step()

            epoch_log = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "lr": scheduler.get_last_lr()[0],
            }
            training_log.append(epoch_log)
            logger.info(
                "Epoch %3d/%d — loss: %.4f  train_acc: %.4f  val_acc: %.4f",
                epoch, self.epochs, avg_train_loss, train_acc, val_acc,
            )

            # — Checkpointing —
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_no_improve = 0
                torch.save({
                    "epoch": epoch,
                    "arch": self.arch,
                    "feature_type": self.feature_type,
                    "n_features": n_features,
                    "hidden_dim": self.hidden_dim,
                    "dropout": self.dropout,
                    "val_accuracy": val_acc,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                }, str(checkpoint_path))
                logger.info("  ✓ Checkpoint saved (val_acc=%.4f)", val_acc)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    logger.info("Early stopping at epoch %d (patience=%d)", epoch, self.patience)
                    break

        # ── Test evaluation ────────────────────────────────────────────────────
        checkpoint = torch.load(str(checkpoint_path), map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                if isinstance(batch, (list, tuple)):
                    feats, labels = batch[0].to(self.device), batch[1].to(self.device)
                else:
                    feats = batch["feature"].to(self.device)
                    labels = batch["label"].to(self.device)
                preds = model(feats).argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())

        test_metrics = _compute_metrics(all_preds, all_labels)
        logger.info("Test accuracy: %.4f  Macro F1: %.4f",
                    test_metrics["accuracy"], test_metrics["f1_macro"])

        # ── Save artefacts ────────────────────────────────────────────────────
        log_path = exported_dir / "ser_training_log.json"
        eval_path = exported_dir / "ser_evaluation.json"
        with open(log_path, "w") as f:
            json.dump(training_log, f, indent=2)
        with open(eval_path, "w") as f:
            json.dump({
                "arch": self.arch,
                "feature_type": self.feature_type,
                "best_val_accuracy": best_val_acc,
                "test_metrics": test_metrics,
                "emotion_labels": EMOTION_LABELS,
            }, f, indent=2)
        logger.info("Training complete. Artefacts saved to %s/", exported_dir)

        return {
            "best_val_accuracy": best_val_acc,
            "test_metrics": test_metrics,
            "training_log": training_log,
            "checkpoint_path": str(checkpoint_path),
        }


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S.H.I.E.L.D. SER Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--arch", default="cnn_lstm",
                        choices=["cnn", "bilstm", "cnn_lstm"],
                        help="Model architecture.")
    parser.add_argument("--feature-type", default="mfcc",
                        choices=["mfcc", "mel", "chroma"],
                        help="Audio feature type to train on.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", default=".", help="Project root directory.")
    parser.add_argument("--device", default=None, help="torch device (e.g. cuda:0).")
    parser.add_argument("--mock", action="store_true",
                        help="Run on synthetic mock data for smoke-testing.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    trainer = SERTrainer(
        arch=args.arch,
        feature_type=args.feature_type,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        patience=args.patience,
        seed=args.seed,
        root=args.root,
        device=args.device,
    )
    results = trainer.train(mock=args.mock)
    print(f"\n[SER Training Complete]")
    print(f"  Best val accuracy : {results['best_val_accuracy']:.4f}")
    print(f"  Test accuracy     : {results['test_metrics']['accuracy']:.4f}")
    print(f"  Test macro F1     : {results['test_metrics']['f1_macro']:.4f}")
    print(f"  Checkpoint        : {results['checkpoint_path']}")


if __name__ == "__main__":
    main()
