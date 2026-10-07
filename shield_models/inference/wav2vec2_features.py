"""
wav2vec2_features.py
====================
Pooled wav2vec2 hidden-state embeddings for the SER v2 head.

The SER v2 classifier (``ser_w2v_mlp*.onnx``) was trained on a 1536-d
utterance embedding: the hidden states of transformer layer 3 of
``facebook/wav2vec2-base``, mean- and std-pooled over time and concatenated
as ``[mean, std]`` (see ``exported/ser_w2v_meta.json``).

Only the first ``layer`` transformer blocks are kept after loading — blocks
above the tapped layer never influence its output, so dropping them cuts
backbone compute by ~75 % for layer 3 of 12.
"""

from __future__ import annotations

import logging

import numpy as np

from shield_models.inference.artifacts import ModelUnavailableError

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16_000
# The wav2vec2 conv front-end needs at least one 25 ms receptive field.
_MIN_SAMPLES = 400


class Wav2Vec2LayerFeatureExtractor:
    """Callable mapping a 16 kHz waveform to a pooled layer embedding.

    Args:
        backbone: Hugging Face model id or local path of the wav2vec2 model.
        layer: Index into ``hidden_states`` (0 = encoder input, 3 = output of
            the third transformer block).
        local_files_only: Do not hit the network; fail if not cached.

    Raises:
        ModelUnavailableError: torch/transformers missing or weights unavailable.
    """

    def __init__(
        self,
        backbone: str = "facebook/wav2vec2-base",
        layer: int = 3,
        local_files_only: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoFeatureExtractor, Wav2Vec2Model
        except ImportError as exc:
            raise ModelUnavailableError(
                f"wav2vec2 feature extraction needs torch and transformers: {exc}"
            ) from exc

        try:
            self._processor = AutoFeatureExtractor.from_pretrained(
                backbone, local_files_only=local_files_only
            )
            model = Wav2Vec2Model.from_pretrained(backbone, local_files_only=local_files_only)
        except Exception as exc:  # noqa: BLE001 — network / cache / format errors
            raise ModelUnavailableError(f"Could not load wav2vec2 backbone '{backbone}': {exc}") from exc

        if not 0 <= layer <= len(model.encoder.layers):
            raise ValueError(f"layer must be in [0, {len(model.encoder.layers)}], got {layer}")
        model.encoder.layers = model.encoder.layers[:layer]
        model.eval()

        self._torch = torch
        self._model = model
        self.backbone = backbone
        self.layer = layer
        self.embedding_dim = 2 * model.config.hidden_size
        logger.info("Wav2Vec2LayerFeatureExtractor ready: %s layer %d", backbone, layer)

    def __call__(self, waveform: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
        """Return the ``[mean, std]`` pooled embedding, shape ``(embedding_dim,)``."""
        if sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(f"Expected {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate} Hz.")
        if waveform.ndim != 1 or waveform.shape[0] < _MIN_SAMPLES:
            raise ValueError(f"Expected a 1-D waveform of >= {_MIN_SAMPLES} samples.")

        inputs = self._processor(
            waveform.astype(np.float32), sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
        )
        with self._torch.inference_mode():
            outputs = self._model(inputs["input_values"], output_hidden_states=True)
        hidden = outputs.hidden_states[self.layer][0]  # (frames, hidden_size)

        mean = hidden.mean(dim=0)
        # torch.std defaults to the unbiased estimator, matching training-time pooling.
        std = hidden.std(dim=0) if hidden.shape[0] > 1 else self._torch.zeros_like(mean)
        return self._torch.cat([mean, std]).numpy().astype(np.float32)
