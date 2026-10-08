"""
train_ser.py
============
S.H.I.E.L.D. Speech Emotion Recognition (SER) training entry point.

The deployed SER model (v2: frozen wav2vec2-base layer 3 + MLP head) was
trained outside this repository; its evaluation, calibration and latency are
recorded in ``shield_models/ser/docs/``. Reproducible SER v2 training is not
implemented here yet, so the real entry point fails with a clear error.

``SERHybridModel`` is the Phase 1 CNN + BiLSTM architecture (MFCC input),
kept as the baseline; ``--smoke-test`` runs a few optimizer steps on random
tensors to check the training loop, writing only to a temporary directory.

Usage:
    python -m shield_models.training.train_ser --smoke-test
    python -m shield_models.training.train_ser            # exits non-zero: not implemented
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from shield_models.training._smoke import (
    TrainingNotImplementedError,
    smoke_output_dir,
    write_smoke_result,
)

logger = logging.getLogger(__name__)

# ─── Optional PyTorch Imports ──────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False


# ─── PyTorch SER Model Architecture ───────────────────────────────────────────
if _TORCH_AVAILABLE:
    class SERHybridModel(nn.Module):
        """Phase 1 CNN + BiLSTM baseline for Speech Emotion Recognition."""

        def __init__(self, input_dim: int = 39, num_classes: int = 7, hidden_dim: int = 128):
            super().__init__()
            # 1. 1D Convolutional layers for feature extraction
            self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=5, padding=2)
            self.bn1 = nn.BatchNorm1d(64)
            self.relu = nn.ReLU()
            self.maxpool = nn.MaxPool1d(kernel_size=2)
            self.dropout1 = nn.Dropout(0.3)

            self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(128)

            # 2. Bidirectional LSTM for temporal dependencies
            self.bilstm = nn.LSTM(
                input_size=128,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.3,
            )

            # 3. Dense classification head
            self.fc1 = nn.Linear(hidden_dim * 2, 64)
            self.dropout2 = nn.Dropout(0.3)
            self.fc2 = nn.Linear(64, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x shape: (batch, input_dim, seq_len)
            x = self.dropout1(self.maxpool(self.relu(self.bn1(self.conv1(x)))))
            x = self.maxpool(self.relu(self.bn2(self.conv2(x))))

            # Reshape for LSTM: (batch, seq_len, features)
            x = x.transpose(1, 2)
            lstm_out, _ = self.bilstm(x)

            # Global Average Pooling over time dimension
            out = torch.mean(lstm_out, dim=1)
            out = self.relu(self.fc1(out))
            out = self.dropout2(out)
            logits = self.fc2(out)
            return logits


# ─── SER Trainer Class ────────────────────────────────────────────────────────
class SERTrainer:
    """Training entry point for Speech Emotion Recognition."""

    def __init__(
        self,
        epochs: int = 10,
        batch_size: int = 32,
        lr: float = 1e-3,
        device: Optional[str] = None,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device or "cpu"

    def train(self) -> Dict[str, Any]:
        """Train SER v2 on RAVDESS + TESS. Not implemented in this repository."""
        raise TrainingNotImplementedError(
            "SER v2 training is not implemented in this repository. The released model "
            "(wav2vec2-base layer 3 + MLP) was trained externally; see "
            "shield_models/ser/docs/decisions_log_entry.md and shield_models/exported/model_card.md."
        )

    def smoke_test(self, steps: int = 2, out_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Run a few optimizer steps of ``SERHybridModel`` on random tensors.

        Checks that the forward/backward loop runs. Writes ``ser_smoke_test.json``
        to a new temporary directory (under ``out_dir`` if given).
        """
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for the SER smoke test.")

        torch.manual_seed(0)
        model = SERHybridModel().to(self.device)
        optimizer = AdamW(model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        batch = min(self.batch_size, 4)
        losses = []
        for _ in range(steps):
            x = torch.randn(batch, 39, 50, device=self.device)
            y = torch.randint(0, 7, (batch,), device=self.device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(round(float(loss.item()), 4))

        path = write_smoke_result(
            smoke_output_dir(out_dir),
            "ser_smoke_test.json",
            {"model": "SERHybridModel (random init)", "steps": steps, "losses": losses},
        )
        logger.info("SER smoke test wrote %s", path)
        return {"output_path": str(path), "losses": losses}


def main() -> None:
    parser = argparse.ArgumentParser(description="S.H.I.E.L.D. SER training entry point")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a few steps on random tensors; writes only to a temp dir.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    trainer = SERTrainer(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    if args.smoke_test:
        res = trainer.smoke_test()
        print(f"[SMOKE TEST] SER training loop ran. Output (not metrics): {res['output_path']}")
        return

    try:
        trainer.train()
    except TrainingNotImplementedError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
