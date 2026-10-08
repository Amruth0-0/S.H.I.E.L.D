"""
train_toxicity.py
=================
S.H.I.E.L.D. Toxicity Classification training entry point.

The released toxicity model (fine-tuned ``distilbert-base-uncased``, binary
toxic / non_toxic on Jigsaw) was trained outside this repository; its training
log and test metrics are ``shield_models/exported/toxicity_training_log.json``
and ``toxicity_evaluation.json``. Reproducible fine-tuning is not implemented
here yet, so the real entry point fails with a clear error.

``--smoke-test`` trains a tiny bag-of-words classifier for a few steps on a
handful of in-memory sentences to check the text cleaning + training loop,
writing only to a temporary directory. It does not touch DistilBERT.

Usage:
    python -m shield_models.training.train_toxicity --smoke-test
    python -m shield_models.training.train_toxicity      # exits non-zero: not implemented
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

# ─── Optional Heavy Imports ───────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

# Toy sentences for the smoke test only (label 1 = toxic).
_SMOKE_SAMPLES = [
    ("have a great day", 0),
    ("thanks for the help", 0),
    ("you are an idiot", 1),
    ("shut up you loser", 1),
]


class ToxicityTrainer:
    """Training entry point for the toxicity classifier."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        epochs: int = 5,
        batch_size: int = 32,
        lr: float = 2e-5,
    ) -> None:
        self.model_name = model_name
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def train(self) -> Dict[str, Any]:
        """Fine-tune the transformer on Jigsaw. Not implemented in this repository."""
        raise TrainingNotImplementedError(
            f"Fine-tuning {self.model_name} is not implemented in this repository. The released "
            "toxicity model was trained externally; see shield_models/exported/model_card.md."
        )

    def smoke_test(self, steps: int = 3, out_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Train a tiny bag-of-words classifier on toy sentences for a few steps.

        Writes ``toxicity_smoke_test.json`` to a new temporary directory
        (under ``out_dir`` if given).
        """
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for the toxicity smoke test.")

        from shield_models.preprocessing.text_preprocessing import TextPreprocessor

        cleaner = TextPreprocessor()
        texts = [cleaner.clean(t) for t, _ in _SMOKE_SAMPLES]
        vocab = {w: i for i, w in enumerate(sorted({w for t in texts for w in t.split()}))}
        tokens = [torch.tensor([vocab[w] for w in t.split()]) for t in texts]
        offsets = torch.tensor([0] + [len(t) for t in tokens[:-1]]).cumsum(0)
        flat = torch.cat(tokens)
        labels = torch.tensor([y for _, y in _SMOKE_SAMPLES])

        torch.manual_seed(0)
        embed = nn.EmbeddingBag(len(vocab), 8)
        head = nn.Linear(8, 2)
        optimizer = torch.optim.SGD(list(embed.parameters()) + list(head.parameters()), lr=0.5)
        criterion = nn.CrossEntropyLoss()

        losses = []
        for _ in range(steps):
            optimizer.zero_grad()
            loss = criterion(head(embed(flat, offsets)), labels)
            loss.backward()
            optimizer.step()
            losses.append(round(float(loss.item()), 4))

        path = write_smoke_result(
            smoke_output_dir(out_dir),
            "toxicity_smoke_test.json",
            {"model": "EmbeddingBag toy classifier", "n_samples": len(texts), "steps": steps, "losses": losses},
        )
        logger.info("Toxicity smoke test wrote %s", path)
        return {"output_path": str(path), "losses": losses}


def main() -> None:
    parser = argparse.ArgumentParser(description="S.H.I.E.L.D. toxicity training entry point")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a toy training loop; writes only to a temp dir.",
    )
    parser.add_argument("--model-name", default="distilbert-base-uncased", help="Base transformer name.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    trainer = ToxicityTrainer(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    if args.smoke_test:
        res = trainer.smoke_test()
        print(f"[SMOKE TEST] Toxicity training loop ran. Output (not metrics): {res['output_path']}")
        return

    try:
        trainer.train()
    except TrainingNotImplementedError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
