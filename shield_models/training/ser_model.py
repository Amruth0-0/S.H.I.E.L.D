"""
ser_model.py
============
S.H.I.E.L.D. Speech Emotion Recognition Model Architectures

Three candidate architectures sharing a common interface:

  CNNSERModel       — 2-D convolutional classifier over (C, T) feature maps
  BiLSTMSERModel    — Bidirectional LSTM over the time axis
  CNNLSTMSERModel   — CNN encoder → LSTM sequence model (default / recommended)

All models output raw logits over the 7 unified S.H.I.E.L.D. emotion classes:
  neutral · happy · sad · angry · fearful · disgust · surprised

Usage
-----
    from shield_models.training.ser_model import build_ser_model

    model = build_ser_model("cnn_lstm", n_mfcc=39)
    logits = model(features)          # features: (B, 1, 39, T) float tensor
    probs   = torch.softmax(logits, dim=-1)
"""

from __future__ import annotations

import logging
from typing import Dict, Literal

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

NUM_CLASSES: int = 7          # neutral, happy, sad, angry, fearful, disgust, surprised
ArchType = Literal["cnn", "bilstm", "cnn_lstm"]


# ─── Base interface ───────────────────────────────────────────────────────────


class BaseSERModel(nn.Module):
    """Shared interface for all SER architectures."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape ``(B, NUM_CLASSES)``."""
        raise NotImplementedError

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities of shape ``(B, NUM_CLASSES)``."""
        return torch.softmax(self.forward(x), dim=-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return predicted class indices of shape ``(B,)``."""
        return self.forward(x).argmax(dim=-1)

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES


# ─── CNN Model ────────────────────────────────────────────────────────────────


class CNNSERModel(BaseSERModel):
    """2-D CNN classifier operating on (C, T) feature maps.

    Input shape: ``(B, 1, n_features, n_frames)`` — single-channel image.
    Output shape: ``(B, NUM_CLASSES)`` — raw logits.

    Architecture::

        Conv2d(1→32, 3×3) → BN → ReLU → MaxPool(2×2)
        Conv2d(32→64, 3×3) → BN → ReLU → MaxPool(2×2)
        Conv2d(64→128, 3×3) → BN → ReLU → AdaptiveAvgPool(1×1)
        Flatten → Dropout → Linear(128 → hidden_dim) → ReLU → Linear → 7

    Args:
        n_features: Feature dimension (39 for MFCC, 128 for Mel, 12 for Chroma).
        hidden_dim: Hidden layer width before classification head. Defaults to 256.
        dropout: Dropout probability. Defaults to 0.3.
    """

    def __init__(
        self,
        n_features: int = 39,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_features = n_features

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features, n_frames) → add channel dim → (B, 1, n_features, n_frames)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.classifier(self.features(x))


# ─── BiLSTM Model ─────────────────────────────────────────────────────────────


class BiLSTMSERModel(BaseSERModel):
    """Bidirectional LSTM classifier operating over the time axis.

    Input shape: ``(B, n_features, n_frames)``
    Output shape: ``(B, NUM_CLASSES)`` — raw logits.

    Architecture::

        Permute → (B, T, n_features)
        BiLSTM(n_features → hidden_dim, num_layers=2)
        Take last forward+backward hidden → Dropout → Linear → 7

    Args:
        n_features: Feature dimension (input size of LSTM).
        hidden_dim: LSTM hidden size per direction. Defaults to 256.
        num_layers: Number of stacked LSTM layers. Defaults to 2.
        dropout: Dropout between LSTM layers and before classifier. Defaults to 0.3.
    """

    def __init__(
        self,
        n_features: int = 39,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Bidirectional → 2 × hidden_dim
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features, T) → (B, T, n_features)
        x = x.permute(0, 2, 1)
        _, (hidden, _) = self.lstm(x)
        # hidden: (num_layers * 2, B, hidden_dim) → take top forward + backward
        forward_h = hidden[-2]   # last layer, forward direction
        backward_h = hidden[-1]  # last layer, backward direction
        out = torch.cat([forward_h, backward_h], dim=-1)  # (B, 2*hidden_dim)
        return self.classifier(out)


# ─── CNN + LSTM Hybrid Model (default / recommended) ─────────────────────────


class CNNLSTMSERModel(BaseSERModel):
    """CNN encoder followed by an LSTM sequence model (recommended default).

    The CNN extracts local spectro-temporal patterns; the LSTM captures
    global temporal dynamics.

    Input shape: ``(B, n_features, n_frames)``
    Output shape: ``(B, NUM_CLASSES)`` — raw logits.

    Architecture::

        Unsqueeze → (B, 1, n_features, T)
        Conv2d(1→32, 3×3) → BN → ReLU → MaxPool(freq_dim=2)
        Conv2d(32→64, 3×3) → BN → ReLU → MaxPool(freq_dim=2)
        Reshape: (B, T, 64 * freq_reduced)
        LSTM(input → hidden_dim, num_layers=2, bidirectional=False)
        Take last hidden → Dropout → Linear → 7

    Args:
        n_features: Feature dimension (input height of CNN). Defaults to 39.
        cnn_channels: Output channels for final CNN block. Defaults to 64.
        hidden_dim: LSTM hidden size. Defaults to 256.
        num_lstm_layers: Number of LSTM layers. Defaults to 2.
        dropout: Dropout rate. Defaults to 0.3.
    """

    def __init__(
        self,
        n_features: int = 39,
        cnn_channels: int = 64,
        hidden_dim: int = 256,
        num_lstm_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.cnn_channels = cnn_channels

        # CNN encoder (operates over frequency axis)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),   # pool only frequency, keep time
            nn.Conv2d(32, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(cnn_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),   # pool only frequency, keep time
        )

        # Compute CNN output frequency dim dynamically
        reduced_freq = n_features // 4  # two 2× maxpools on freq axis
        lstm_input_size = cnn_channels * max(reduced_freq, 1)

        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features, T)
        if x.dim() == 3:
            x = x.unsqueeze(1)  # → (B, 1, n_features, T)

        cnn_out = self.cnn(x)  # → (B, C, freq_reduced, T)
        B, C, F, T = cnn_out.shape
        # Reshape: merge freq channels → time sequence input
        cnn_out = cnn_out.permute(0, 3, 1, 2)   # (B, T, C, F)
        cnn_out = cnn_out.reshape(B, T, C * F)   # (B, T, C*F)

        _, (hidden, _) = self.lstm(cnn_out)
        last_hidden = hidden[-1]  # (B, hidden_dim)
        return self.classifier(last_hidden)


# ─── Factory ──────────────────────────────────────────────────────────────────


def build_ser_model(
    arch: ArchType = "cnn_lstm",
    n_features: int = 39,
    hidden_dim: int = 256,
    dropout: float = 0.3,
    **kwargs,
) -> BaseSERModel:
    """Instantiate a SER model by architecture name.

    Args:
        arch: One of ``'cnn'``, ``'bilstm'``, ``'cnn_lstm'``.
        n_features: Input feature dimension (height of spectrogram).
        hidden_dim: Hidden layer width.
        dropout: Dropout rate.
        **kwargs: Additional kwargs forwarded to the model constructor.

    Returns:
        Instantiated ``BaseSERModel`` subclass.

    Raises:
        ValueError: If ``arch`` is not a supported architecture name.
    """
    registry: Dict[str, type] = {
        "cnn": CNNSERModel,
        "bilstm": BiLSTMSERModel,
        "cnn_lstm": CNNLSTMSERModel,
    }
    if arch not in registry:
        raise ValueError(
            f"Unknown SER architecture: '{arch}'. "
            f"Supported: {sorted(registry.keys())}"
        )
    model_cls = registry[arch]
    model = model_cls(
        n_features=n_features,
        hidden_dim=hidden_dim,
        dropout=dropout,
        **kwargs,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Built SER model: %s — %s parameters", arch.upper(), f"{n_params:,}")
    return model
