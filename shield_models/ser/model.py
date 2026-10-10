"""
model.py
========
SER v2 architecture, rebuilt from the shipped ``ser_w2v_full.onnx`` graph.

::

    audio (1, samples) float32, 16 kHz
      ─► (x - mean) / sqrt(var + 1e-7)                 waveform normalisation (HF feature extractor)
      ─► wav2vec2-base, first 3 transformer layers     == hidden_states[3] of the full model
      ─► [mean_t, std_t] (unbiased std) → (1, 1536)    utterance pooling
      ─► (f - mu) / sd                                 train-set feature statistics (buffers)
      ─► Linear 1536→512 ─ BN ─ ReLU ─ Dropout
         Linear  512→256 ─ BN ─ ReLU ─ Dropout
         Linear  256→7                                 logits (LABELS order)

Parameter names (``w2v.*``, ``mu``, ``sd``, ``head.net.{0,1,4,5,8}.*``) are the
initializer names in the shipped graph, so an export of :class:`SERFullModel`
is structurally identical to it.

The backbone is frozen: training caches pooled features once
(:func:`pooled_features`) and fits only :class:`SERHead`.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

LABELS = ("neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised")
BACKBONE = "facebook/wav2vec2-base"
LAYER = 3
EMBED_DIM = 768
FEATURE_DIM = 2 * EMBED_DIM
WAVEFORM_EPS = 1e-7


def normalize_waveform(audio: torch.Tensor) -> torch.Tensor:
    """Zero-mean / unit-variance over the whole input (batch of one)."""
    centred = audio - audio.mean()
    return centred / torch.sqrt((centred * centred).mean() + WAVEFORM_EPS)


def load_backbone(name: str = BACKBONE, layer: int = LAYER, revision: Optional[str] = None) -> nn.Module:
    """``Wav2Vec2Model`` truncated to its first ``layer`` transformer layers, frozen, eval mode."""
    from transformers import Wav2Vec2Model

    model = Wav2Vec2Model.from_pretrained(name, revision=revision)
    return truncate_backbone(model, layer)


def truncate_backbone(model: nn.Module, layer: int = LAYER) -> nn.Module:
    """Keep encoder layers ``0 .. layer-1``; the output equals ``hidden_states[layer]``."""
    if not 1 <= layer <= len(model.encoder.layers):
        raise ValueError(f"layer must be in 1..{len(model.encoder.layers)}, got {layer}")
    model.encoder.layers = nn.ModuleList(list(model.encoder.layers)[:layer])
    model.config.num_hidden_layers = layer
    model.config.mask_time_prob = 0.0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def pool(hidden: torch.Tensor) -> torch.Tensor:
    """(frames, dim) → (2·dim,) = [mean, unbiased std] over frames."""
    return torch.cat([hidden.mean(dim=0), hidden.std(dim=0)], dim=-1)


@torch.no_grad()
def pooled_features(backbone: nn.Module, audio: torch.Tensor) -> torch.Tensor:
    """1-D float waveform → (1536,) pooled layer-3 features (the head's raw input)."""
    x = normalize_waveform(audio.reshape(1, -1).float())
    hidden = backbone(x).last_hidden_state.squeeze(0)
    return pool(hidden)


class SERHead(nn.Module):
    """MLP head; module path ``net.{0,1,4,5,8}`` matches the shipped graph."""

    def __init__(self, in_dim: int = FEATURE_DIM, num_classes: int = len(LABELS), dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SERFullModel(nn.Module):
    """Raw audio → logits: what ``ser_w2v_full.onnx`` contains."""

    def __init__(self, backbone: nn.Module, head: SERHead, mu: torch.Tensor, sd: torch.Tensor):
        super().__init__()
        self.w2v = backbone
        self.head = head
        self.register_buffer("mu", mu.reshape(1, -1).float().clone())
        self.register_buffer("sd", sd.reshape(1, -1).float().clone())

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        hidden = self.w2v(normalize_waveform(audio)).last_hidden_state.squeeze(0)
        feats = pool(hidden).unsqueeze(0)
        return self.head((feats - self.mu) / self.sd)
