"""
train_toxicity.py
=================
S.H.I.E.L.D. Toxicity Classification — Fine-tuning Script

Fine-tunes a HuggingFace transformer (default: DistilBERT) on Jigsaw
Toxic Comment Classification data for binary toxicity detection.

Usage
-----
    # Fine-tune DistilBERT for 5 epochs
    python -m shield_models.training.train_toxicity

    # Use HateBERT with custom settings
    python -m shield_models.training.train_toxicity \\
        --model GroNLP/hateBERT \\
        --epochs 10 \\
        --lr 2e-5

    # Smoke-test on mock data
    python -m shield_models.training.train_toxicity --mock --epochs 1

Outputs
-------
    shield_models/exported/best_toxicity_model/    — HuggingFace checkpoint dir
    shield_models/exported/toxicity_training_log.json
    shield_models/exported/toxicity_evaluation.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

TOXICITY_LABELS = ["non_toxic", "toxic"]
NUM_CLASSES = 2


# ─── Metrics ──────────────────────────────────────────────────────────────────

def _compute_metrics(
    all_preds: List[int],
    all_labels: List[int],
) -> Dict:
    """Compute macro/weighted F1, precision, recall, and confusion matrix."""
    try:
        from sklearn.metrics import (
            f1_score, precision_score, recall_score,
            confusion_matrix, classification_report,
        )
    except ImportError as exc:
        raise ImportError("scikit-learn required: pip install scikit-learn") from exc

    return {
        "f1_macro": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(all_labels, all_preds, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(all_labels, all_preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(all_labels, all_preds, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(all_labels, all_preds, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            all_labels, all_preds,
            target_names=TOXICITY_LABELS,
            zero_division=0,
        ),
    }


# ─── ToxicityTrainer ─────────────────────────────────────────────────────────


class ToxicityTrainer:
    """Manages the complete toxicity model fine-tuning lifecycle.

    Args:
        model_name: HuggingFace model identifier.
        epochs: Maximum training epochs.
        lr: Peak learning rate for AdamW.
        batch_size: Training batch size.
        warmup_ratio: Fraction of steps used for linear LR warmup.
        weight_decay: AdamW weight decay.
        dropout: Classifier dropout.
        patience: Early stopping patience (epochs without val improvement).
        max_length: Max token sequence length for the tokenizer.
        seed: Random seed.
        root: Project root directory.
        device: PyTorch device. Auto-detected if None.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        epochs: int = 5,
        lr: float = 2e-5,
        batch_size: int = 32,
        warmup_ratio: float = 0.06,
        weight_decay: float = 0.01,
        dropout: float = 0.1,
        patience: int = 3,
        max_length: int = 128,
        seed: int = 42,
        root: str | Path = ".",
        device: Optional[str] = None,
    ) -> None:
        import torch
        self.model_name = model_name
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.warmup_ratio = warmup_ratio
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.patience = patience
        self.max_length = max_length
        self.seed = seed
        self.root = Path(root)
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(seed)
        np.random.seed(seed)
        logger.info(
            "ToxicityTrainer — model=%s  device=%s", model_name, self.device
        )

    # ── Mock data ─────────────────────────────────────────────────────────────

    def _make_mock_loaders(self) -> Tuple:
        """Synthetic loaders for smoke-testing without Jigsaw data."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        seq_len = self.max_length
        n_train, n_val, n_test = 128, 32, 32

        def _make(n):
            ids = torch.randint(0, 30000, (n, seq_len))
            mask = torch.ones(n, seq_len, dtype=torch.long)
            labels = torch.randint(0, 2, (n,))
            return DataLoader(TensorDataset(ids, mask, labels),
                              batch_size=self.batch_size, shuffle=True)

        logger.info("Using MOCK data — real Jigsaw dataset not loaded")
        return _make(n_train), _make(n_val), _make(n_test)

    # ── Real data ─────────────────────────────────────────────────────────────

    def _make_real_loaders(self) -> Tuple:
        """Load tokenized Jigsaw data via ShieldDataLoader."""
        from shield_models.data.dataloader import ShieldDataLoader
        from shield_models.preprocessing.tokenization import ShieldTokenizer
        from shield_models.preprocessing.dataset_manager import DatasetManager

        manager = DatasetManager(root=self.root)
        try:
            manifest = manager.load_manifest("jigsaw_manifest")
        except FileNotFoundError:
            raise FileNotFoundError(
                "Jigsaw manifest not found. Run the preprocessing pipeline first:\n"
                "  python -m shield_models.preprocessing.dataset_manager --generate-mock --process-all"
            )

        tokenizer = ShieldTokenizer(
            model_name=self.model_name, max_length=self.max_length
        )
        loaders = {}
        for split in ("train", "val", "test"):
            loaders[split] = ShieldDataLoader.get_text_loader(
                manifest=manifest,
                tokenizer=tokenizer,
                split=split,
                batch_size=self.batch_size,
                shuffle=(split == "train"),
            )
        return loaders["train"], loaders["val"], loaders["test"]

    # ── Class weights ─────────────────────────────────────────────────────────

    def _compute_class_weights(self, loader) -> "torch.Tensor":
        import torch
        counts = np.zeros(NUM_CLASSES, dtype=np.float32)
        for batch in loader:
            labels = batch[2] if isinstance(batch, (list, tuple)) else batch["label"]
            for lbl in labels.numpy():
                counts[int(lbl)] += 1
        counts = np.where(counts == 0, 1, counts)
        weights = counts.sum() / (NUM_CLASSES * counts)
        return torch.tensor(weights, dtype=torch.float32).to(self.device)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, mock: bool = False) -> Dict:
        """Run the full fine-tuning pipeline.

        Args:
            mock: If True, use synthetic data.

        Returns:
            Dict with ``'best_val_f1'``, ``'test_metrics'``, ``'training_log'``.
        """
        import torch
        import torch.nn as nn
        from shield_models.training.toxicity_model import build_toxicity_model

        # ── Data ──────────────────────────────────────────────────────────────
        if mock:
            train_loader, val_loader, test_loader = self._make_mock_loaders()
        else:
            train_loader, val_loader, test_loader = self._make_real_loaders()

        # ── Model ─────────────────────────────────────────────────────────────
        model = build_toxicity_model(
            model_name=self.model_name, dropout=self.dropout
        ).to(self.device)

        # ── Loss (weighted for class imbalance) ───────────────────────────────
        class_weights = self._compute_class_weights(train_loader)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        # ── Optimizer + Scheduler ─────────────────────────────────────────────
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        total_steps = len(train_loader) * self.epochs
        warmup_steps = math.ceil(total_steps * self.warmup_ratio)

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return float(current_step) / max(warmup_steps, 1)
            progress = float(current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # ── Output dir ────────────────────────────────────────────────────────
        exported_dir = self.root / "shield_models/exported"
        exported_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = exported_dir / "best_toxicity_model"

        # ── Training loop ─────────────────────────────────────────────────────
        best_val_f1 = 0.0
        epochs_no_improve = 0
        training_log: List[Dict] = []

        for epoch in range(1, self.epochs + 1):
            # — Train —
            model.train()
            epoch_loss, n_samples = 0.0, 0
            for batch in train_loader:
                if isinstance(batch, (list, tuple)):
                    ids, mask, labels = (
                        batch[0].to(self.device),
                        batch[1].to(self.device),
                        batch[2].to(self.device),
                    )
                else:
                    ids = batch["input_ids"].to(self.device)
                    mask = batch["attention_mask"].to(self.device)
                    labels = batch["label"].to(self.device)

                optimizer.zero_grad()
                out = model(ids, mask)
                loss = criterion(out.logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item() * ids.size(0)
                n_samples += ids.size(0)

            avg_loss = epoch_loss / max(n_samples, 1)

            # — Validation —
            model.eval()
            val_preds, val_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    if isinstance(batch, (list, tuple)):
                        ids, mask, labels = (
                            batch[0].to(self.device),
                            batch[1].to(self.device),
                            batch[2].to(self.device),
                        )
                    else:
                        ids = batch["input_ids"].to(self.device)
                        mask = batch["attention_mask"].to(self.device)
                        labels = batch["label"].to(self.device)
                    preds = model(ids, mask).logits.argmax(dim=-1)
                    val_preds.extend(preds.cpu().numpy().tolist())
                    val_labels.extend(labels.cpu().numpy().tolist())

            from sklearn.metrics import f1_score
            val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))

            epoch_log = {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_f1_macro": round(val_f1, 4),
                "lr": scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else self.lr,
            }
            training_log.append(epoch_log)
            logger.info(
                "Epoch %2d/%d — loss: %.4f  val_f1_macro: %.4f",
                epoch, self.epochs, avg_loss, val_f1,
            )

            # — Checkpoint —
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                epochs_no_improve = 0
                # Save HuggingFace-style checkpoint
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                model.backbone.save_pretrained(str(checkpoint_dir))
                # Also save full training state
                torch.save({
                    "epoch": epoch,
                    "model_name": self.model_name,
                    "val_f1_macro": val_f1,
                    "model_state_dict": model.state_dict(),
                }, str(exported_dir / "best_toxicity_state.pt"))
                logger.info("  ✓ Checkpoint saved (val_f1=%.4f)", val_f1)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    logger.info("Early stopping at epoch %d (patience=%d)", epoch, self.patience)
                    break

        # ── Test evaluation ────────────────────────────────────────────────────
        state = torch.load(str(exported_dir / "best_toxicity_state.pt"), map_location=self.device)
        model.load_state_dict(state["model_state_dict"])
        model.eval()

        test_preds, test_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                if isinstance(batch, (list, tuple)):
                    ids, mask, labels = (
                        batch[0].to(self.device),
                        batch[1].to(self.device),
                        batch[2].to(self.device),
                    )
                else:
                    ids = batch["input_ids"].to(self.device)
                    mask = batch["attention_mask"].to(self.device)
                    labels = batch["label"].to(self.device)
                preds = model(ids, mask).logits.argmax(dim=-1)
                test_preds.extend(preds.cpu().numpy().tolist())
                test_labels.extend(labels.cpu().numpy().tolist())

        test_metrics = _compute_metrics(test_preds, test_labels)
        logger.info(
            "Test macro F1: %.4f  Weighted F1: %.4f",
            test_metrics["f1_macro"], test_metrics["f1_weighted"],
        )

        # ── Save artefacts ────────────────────────────────────────────────────
        with open(exported_dir / "toxicity_training_log.json", "w") as f:
            json.dump(training_log, f, indent=2)
        serialisable_metrics = {k: v for k, v in test_metrics.items() if k != "classification_report"}
        with open(exported_dir / "toxicity_evaluation.json", "w") as f:
            json.dump({
                "model_name": self.model_name,
                "best_val_f1_macro": best_val_f1,
                "test_metrics": serialisable_metrics,
                "toxicity_labels": TOXICITY_LABELS,
            }, f, indent=2)
        print(test_metrics["classification_report"])
        logger.info("Fine-tuning complete. Artefacts saved to %s/", exported_dir)

        return {
            "best_val_f1": best_val_f1,
            "test_metrics": test_metrics,
            "training_log": training_log,
            "checkpoint_dir": str(checkpoint_dir),
        }


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S.H.I.E.L.D. Toxicity Model Fine-tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default="distilbert-base-uncased",
                        help="HuggingFace model identifier.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", default=".")
    parser.add_argument("--device", default=None)
    parser.add_argument("--mock", action="store_true",
                        help="Run on synthetic mock data for smoke-testing.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    trainer = ToxicityTrainer(
        model_name=args.model,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        patience=args.patience,
        max_length=args.max_length,
        seed=args.seed,
        root=args.root,
        device=args.device,
    )
    results = trainer.train(mock=args.mock)
    print(f"\n[Toxicity Fine-tuning Complete]")
    print(f"  Best val macro F1 : {results['best_val_f1']:.4f}")
    print(f"  Test macro F1     : {results['test_metrics']['f1_macro']:.4f}")
    print(f"  Test weighted F1  : {results['test_metrics']['f1_weighted']:.4f}")
    print(f"  Checkpoint dir    : {results['checkpoint_dir']}")


if __name__ == "__main__":
    main()
