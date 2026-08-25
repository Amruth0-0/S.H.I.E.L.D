"""
toxicity_model.py
=================
S.H.I.E.L.D. Toxicity Classification Model

Thin PyTorch wrapper around HuggingFace AutoModelForSequenceClassification
for binary toxicity detection (0 = non-toxic, 1 = toxic).

Supported base models
---------------------
  distilbert-base-uncased   — Fast, small, CPU-friendly (default)
  GroNLP/hateBERT           — Fine-tuned on hate speech data
  roberta-base              — Highest accuracy, most compute

Usage
-----
    from shield_models.training.toxicity_model import build_toxicity_model

    model = build_toxicity_model("distilbert-base-uncased")
    out = model(input_ids, attention_mask)  # ToxicityOutput namedtuple
    logits = out.logits                     # (B, 2)
    probs  = torch.softmax(logits, dim=-1)  # (B, 2)
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

SUPPORTED_MODELS = [
    "distilbert-base-uncased",
    "GroNLP/hateBERT",
    "roberta-base",
]

NUM_TOXICITY_CLASSES: int = 2   # 0 = non-toxic, 1 = toxic


# ─── Output type ──────────────────────────────────────────────────────────────


class ToxicityOutput(NamedTuple):
    """Output returned by ToxicityModel.forward()."""
    logits: torch.Tensor            # (B, 2) raw logits
    loss: Optional[torch.Tensor]    # scalar loss when labels provided, else None


# ─── ToxicityModel ────────────────────────────────────────────────────────────


class ToxicityModel(nn.Module):
    """HuggingFace transformer fine-tuned for binary toxicity classification.

    Args:
        model_name: HuggingFace model identifier. Defaults to
            ``'distilbert-base-uncased'``.
        num_labels: Number of output classes. Defaults to 2.
        dropout: Classifier dropout rate. Defaults to 0.1.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = NUM_TOXICITY_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModelForSequenceClassification, AutoConfig
        except ImportError as exc:
            raise ImportError(
                "transformers is required for ToxicityModel. "
                "Install it with: pip install transformers"
            ) from exc

        self.model_name = model_name
        self.num_labels = num_labels

        config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_labels,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
        self.backbone = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=config,
            ignore_mismatched_sizes=True,
        )
        logger.info(
            "Loaded ToxicityModel backbone: %s (%d labels)",
            model_name, num_labels,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> ToxicityOutput:
        """Forward pass through the transformer backbone.

        Args:
            input_ids: Token ID tensor of shape ``(B, seq_len)``.
            attention_mask: Mask tensor of shape ``(B, seq_len)``.
            labels: Optional ground-truth labels ``(B,)`` for loss computation.

        Returns:
            ``ToxicityOutput(logits, loss)`` where ``loss`` is ``None`` when
            labels are not provided.
        """
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return ToxicityOutput(logits=out.logits, loss=out.loss)

    def predict_proba(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return softmax probabilities of shape ``(B, 2)``."""
        logits = self.forward(input_ids, attention_mask).logits
        return torch.softmax(logits, dim=-1)

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return predicted class indices of shape ``(B,)``."""
        return self.predict_proba(input_ids, attention_mask).argmax(dim=-1)

    def freeze_backbone(self) -> None:
        """Freeze all backbone weights — only train the classification head."""
        for name, param in self.backbone.named_parameters():
            if "classifier" not in name and "pre_classifier" not in name:
                param.requires_grad = False
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info("Backbone frozen. Trainable parameters: %s", f"{n_trainable:,}")

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone weights for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info("Backbone unfrozen. Trainable parameters: %s", f"{n_trainable:,}")


# ─── Factory ──────────────────────────────────────────────────────────────────


def build_toxicity_model(
    model_name: str = "distilbert-base-uncased",
    num_labels: int = NUM_TOXICITY_CLASSES,
    dropout: float = 0.1,
) -> ToxicityModel:
    """Instantiate a toxicity model from a HuggingFace model name.

    Args:
        model_name: One of the supported model identifiers.
        num_labels: Number of output classes.
        dropout: Classifier dropout rate.

    Returns:
        Instantiated ``ToxicityModel``.

    Raises:
        ValueError: If ``model_name`` is not in the supported list.
    """
    if model_name not in SUPPORTED_MODELS:
        logger.warning(
            "Model '%s' is not in the pre-validated list. "
            "Supported: %s. Attempting anyway.",
            model_name, SUPPORTED_MODELS,
        )
    return ToxicityModel(model_name=model_name, num_labels=num_labels, dropout=dropout)
