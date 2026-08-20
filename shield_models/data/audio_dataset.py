"""
audio_dataset.py
================
S.H.I.E.L.D. PyTorch AudioDataset

A lazy-loading PyTorch Dataset that reads pre-extracted feature arrays
(.npy) for Speech Emotion Recognition (SER) model training.

Features
--------
- Lazy loading: features are loaded from disk on demand, not pre-loaded.
- Multi-feature support: MFCC, Mel Spectrogram, Chroma (or all three).
- Augmentation toggle: enables on-the-fly audio augmentation during training.
- Deterministic mode: returns the same feature tensor every time for evaluation.

Usage
-----
    from shield_models.data.audio_dataset import AudioDataset

    train_ds = AudioDataset(
        manifest=train_manifest,
        feature_type="mfcc",
        features_root="datasets/features",
        augment=True,
    )
    sample = train_ds[0]
    # sample["feature"]  → FloatTensor (C, T)
    # sample["label"]    → LongTensor (scalar)
    # sample["sample_id"] → str
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

FeatureType = Literal["mfcc", "mel", "chroma"]

# ─── Optional imports ─────────────────────────────────────────────────────────
try:
    import torch
    from torch.utils.data import Dataset
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    # Stub for environments without torch
    Dataset = object  # type: ignore[assignment,misc]


# ─── AudioDataset ─────────────────────────────────────────────────────────────


class AudioDataset(Dataset):  # type: ignore[misc]
    """Lazy-loading PyTorch Dataset for SER features.

    Args:
        manifest: List of manifest dicts (as produced by DatasetManager).
            Each record must contain ``'sample_id'``, ``'emotion_idx'``,
            and ``'split'`` keys.
        feature_type: Which feature to load. One of ``'mfcc'``, ``'mel'``, ``'chroma'``.
        features_root: Root directory containing ``<feature_type>/<sample_id>.npy`` files.
        augment: Whether to apply on-the-fly augmentations. Defaults to False.
        augment_fn: Optional callable ``(np.ndarray) -> np.ndarray`` for custom augmentation.
        transform: Optional callable applied to the final ``torch.FloatTensor`` feature.
        split: If provided, only load records matching this split.
    """

    def __init__(
        self,
        manifest: List[Dict],
        feature_type: FeatureType = "mfcc",
        features_root: str | Path = "datasets/features",
        augment: bool = False,
        augment_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        transform: Optional[Callable] = None,
        split: Optional[str] = None,
    ) -> None:
        self._require_torch()

        self.feature_type = feature_type
        self.features_root = Path(features_root)
        self.augment = augment
        self.augment_fn = augment_fn
        self.transform = transform

        # Filter by split if requested
        if split is not None:
            self._records = [r for r in manifest if r.get("split") == split]
            logger.info(
                "AudioDataset (%s, %s): %d samples",
                split, feature_type, len(self._records),
            )
        else:
            self._records = list(manifest)
            logger.info(
                "AudioDataset (%s): %d total samples",
                feature_type, len(self._records),
            )

        # Verify feature cache exists for at least the first record
        if self._records:
            self._verify_first_record()

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        """Load and return the feature tensor and label for index ``idx``.

        Returns:
            Dict with keys:
              - ``'feature'``: FloatTensor of shape ``(n_features, n_frames)``
              - ``'label'``: LongTensor scalar
              - ``'sample_id'``: str
              - ``'emotion'``: str (human-readable label)
        """
        record = self._records[idx]
        sample_id: str = record["sample_id"]
        label: int = int(record["emotion_idx"])

        # Load feature array from disk
        npy_path = self.features_root / self.feature_type / f"{sample_id}.npy"
        feature = np.load(str(npy_path)).astype(np.float32)

        # On-the-fly augmentation (training only)
        if self.augment:
            if self.augment_fn is not None:
                feature = self.augment_fn(feature)
            else:
                feature = self._default_augment(feature)

        # Convert to tensor
        feature_tensor = torch.from_numpy(feature)  # (C, T)

        # Optional additional transform
        if self.transform is not None:
            feature_tensor = self.transform(feature_tensor)

        return {
            "feature": feature_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "sample_id": sample_id,
            "emotion": record.get("emotion", "unknown"),
        }

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def n_classes(self) -> int:
        """Return the number of unique emotion classes in this dataset slice."""
        return len({r.get("emotion_idx", -1) for r in self._records})

    @property
    def class_counts(self) -> Dict[int, int]:
        """Return a dict mapping emotion index to sample count."""
        counts: Dict[int, int] = {}
        for r in self._records:
            idx = int(r.get("emotion_idx", -1))
            counts[idx] = counts.get(idx, 0) + 1
        return counts

    @property
    def emotions(self) -> List[str]:
        """Return the unique emotion labels in this dataset slice."""
        return list({r.get("emotion", "unknown") for r in self._records})

    # ── Private helpers ───────────────────────────────────────────────────────

    def _verify_first_record(self) -> None:
        """Log a warning if the first feature file is missing."""
        sample_id = self._records[0]["sample_id"]
        npy_path = self.features_root / self.feature_type / f"{sample_id}.npy"
        if not npy_path.exists():
            logger.warning(
                "Feature file not found for sample '%s': %s. "
                "Run feature extraction pipeline first.",
                sample_id, npy_path,
            )

    @staticmethod
    def _default_augment(feature: np.ndarray) -> np.ndarray:
        """Apply simple feature-domain augmentation (SpecAugment-style time/freq masking).

        Masks a random contiguous block of frames (time masking) and
        a random block of frequency bins (frequency masking).
        """
        augmented = feature.copy()
        n_freq, n_time = augmented.shape

        # Time masking: zero out a random block of up to 20% of frames
        if n_time > 10:
            t_mask = int(n_time * 0.2)
            t_start = np.random.randint(0, n_time - t_mask)
            augmented[:, t_start : t_start + t_mask] = 0.0

        # Frequency masking: zero out a random block of up to 20% of bins
        if n_freq > 5:
            f_mask = int(n_freq * 0.2)
            f_start = np.random.randint(0, n_freq - f_mask)
            augmented[f_start : f_start + f_mask, :] = 0.0

        return augmented

    @staticmethod
    def _require_torch() -> None:
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "torch is required for AudioDataset. "
                "Install it with: pip install torch"
            )

    def __repr__(self) -> str:
        return (
            f"AudioDataset("
            f"feature_type='{self.feature_type}', "
            f"n_samples={len(self)}, "
            f"augment={self.augment})"
        )
