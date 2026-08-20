"""
dataloader.py
=============
S.H.I.E.L.D. Unified DataLoader Interface

Provides the ``ShieldDataLoader`` class with static factory methods for
creating PyTorch ``DataLoader`` instances for both audio (SER) and text
(toxicity detection) datasets.

Usage
-----
    from shield_models.data.dataloader import ShieldDataLoader

    train_loader = ShieldDataLoader.get_audio_loader(
        manifest=train_manifest,
        feature_type="mfcc",
        batch_size=32,
        shuffle=True,
    )

    text_loader = ShieldDataLoader.get_text_loader(
        manifest=text_manifest,
        tokenizer=tokenizer,
        split="train",
        batch_size=64,
        shuffle=True,
    )

    for batch in train_loader:
        features = batch["feature"]        # (B, C, T)
        labels   = batch["label"]          # (B,)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Union

logger = logging.getLogger(__name__)

FeatureType = Literal["mfcc", "mel", "chroma"]

# ─── Optional imports ─────────────────────────────────────────────────────────
try:
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    DataLoader = object  # type: ignore[assignment,misc]
    WeightedRandomSampler = None  # type: ignore[assignment]


# ─── ShieldDataLoader ─────────────────────────────────────────────────────────


class ShieldDataLoader:
    """Factory class providing unified DataLoader construction for S.H.I.E.L.D.

    All methods are static — instantiation is not required.

    Audio DataLoaders
    -----------------
    - ``get_audio_loader()`` — Create a DataLoader for SER audio features.

    Text DataLoaders
    ----------------
    - ``get_text_loader()``  — Create a DataLoader for toxicity text data.
    - ``get_text_loader_from_cache()`` — Create from a pre-tokenized cache file.
    """

    # ── Audio ─────────────────────────────────────────────────────────────────

    @staticmethod
    def get_audio_loader(
        manifest: List[Dict],
        feature_type: FeatureType = "mfcc",
        features_root: str | Path = "datasets/features",
        split: Optional[str] = None,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0,
        augment: bool = False,
        augment_fn: Optional[Callable] = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        balance_classes: bool = False,
    ) -> "DataLoader":
        """Build a PyTorch DataLoader for audio SER features.

        Args:
            manifest: Full audio manifest list from ``DatasetManager``.
            feature_type: Feature representation to load (``'mfcc'``, ``'mel'``, or ``'chroma'``).
            features_root: Root directory containing cached feature ``.npy`` files.
            split: If provided, only load records matching this split value.
            batch_size: Number of samples per batch. Defaults to 32.
            shuffle: Shuffle samples each epoch. Ignored when ``balance_classes=True``.
            num_workers: Number of data loading worker processes. Defaults to 0.
            augment: Apply on-the-fly feature augmentation. Defaults to False.
            augment_fn: Custom augmentation callable. Used when ``augment=True``.
            pin_memory: Pin memory for faster GPU transfer. Defaults to False.
            drop_last: Drop the last incomplete batch. Defaults to False.
            balance_classes: Use ``WeightedRandomSampler`` to oversample minority classes.

        Returns:
            Configured ``torch.utils.data.DataLoader``.
        """
        ShieldDataLoader._require_torch()

        from shield_models.data.audio_dataset import AudioDataset

        dataset = AudioDataset(
            manifest=manifest,
            feature_type=feature_type,
            features_root=features_root,
            augment=augment,
            augment_fn=augment_fn,
            split=split,
        )

        sampler = None
        actual_shuffle = shuffle

        if balance_classes and len(dataset) > 0:
            sampler = ShieldDataLoader._make_weighted_sampler(
                [int(r["emotion_idx"]) for r in dataset._records]
            )
            actual_shuffle = False  # Sampler and shuffle are mutually exclusive

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=actual_shuffle if sampler is None else False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            sampler=sampler,
        )

        logger.info(
            "Audio DataLoader — split: %s, feature: %s, samples: %d, batch_size: %d",
            split or "all", feature_type, len(dataset), batch_size,
        )
        return loader

    # ── Text ──────────────────────────────────────────────────────────────────

    @staticmethod
    def get_text_loader(
        manifest: List[Dict],
        tokenizer,
        split: Optional[str] = None,
        batch_size: int = 64,
        shuffle: bool = True,
        num_workers: int = 0,
        augment: bool = False,
        augment_fn: Optional[Callable[[str], str]] = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        balance_classes: bool = False,
    ) -> "DataLoader":
        """Build a PyTorch DataLoader for text toxicity data (on-the-fly tokenization).

        Args:
            manifest: Text manifest list from ``DatasetManager``.
            tokenizer: ``ShieldTokenizer`` instance used for on-the-fly encoding.
            split: If provided, filter records to this split.
            batch_size: Number of samples per batch. Defaults to 64.
            shuffle: Shuffle samples each epoch. Defaults to True.
            num_workers: Number of worker processes. Defaults to 0.
            augment: Apply text augmentation on-the-fly. Defaults to False.
            augment_fn: Custom text augmentation callable.
            pin_memory: Pin memory for GPU transfer. Defaults to False.
            drop_last: Drop last incomplete batch. Defaults to False.
            balance_classes: Use ``WeightedRandomSampler`` to oversample toxic minority class.

        Returns:
            Configured ``torch.utils.data.DataLoader``.
        """
        ShieldDataLoader._require_torch()

        from shield_models.data.text_dataset import TextDataset

        dataset = TextDataset.from_manifest(
            manifest=manifest,
            tokenizer=tokenizer,
            split=split,
            augment=augment,
            augment_fn=augment_fn,
        )

        sampler = None
        actual_shuffle = shuffle

        if balance_classes and len(dataset) > 0:
            labels = dataset._labels if hasattr(dataset, "_labels") else []
            if labels:
                sampler = ShieldDataLoader._make_weighted_sampler(labels)
                actual_shuffle = False

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=actual_shuffle if sampler is None else False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            sampler=sampler,
        )

        logger.info(
            "Text DataLoader — split: %s, samples: %d, batch_size: %d",
            split or "all", len(dataset), batch_size,
        )
        return loader

    @staticmethod
    def get_text_loader_from_cache(
        cache_path: str | Path,
        split: str = "unknown",
        batch_size: int = 64,
        shuffle: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> "DataLoader":
        """Build a DataLoader from a pre-tokenized cache file.

        This is more efficient than on-the-fly tokenization for large datasets
        because tokenization is performed once and reused across epochs.

        Args:
            cache_path: Path to a ``.pt`` or ``.json`` file from ``ShieldTokenizer.save_cache()``.
            split: Human-readable label for logging.
            batch_size: Number of samples per batch. Defaults to 64.
            shuffle: Shuffle samples. Defaults to False (use True for training).
            num_workers: Worker processes. Defaults to 0.
            pin_memory: Pin memory. Defaults to False.
            drop_last: Drop last batch. Defaults to False.

        Returns:
            Configured ``torch.utils.data.DataLoader``.
        """
        ShieldDataLoader._require_torch()

        from shield_models.data.text_dataset import TextDataset

        dataset = TextDataset.from_cache(cache_path=cache_path, split=split)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

        logger.info(
            "Text DataLoader (cached) — split: %s, samples: %d, batch_size: %d",
            split, len(dataset), batch_size,
        )
        return loader

    # ── Weighted sampler ──────────────────────────────────────────────────────

    @staticmethod
    def _make_weighted_sampler(labels: List[int]) -> "WeightedRandomSampler":
        """Build a ``WeightedRandomSampler`` that oversamples minority classes.

        Args:
            labels: List of integer class labels.

        Returns:
            ``WeightedRandomSampler`` instance.
        """
        import numpy as np

        label_arr = np.array(labels)
        classes, counts = np.unique(label_arr, return_counts=True)
        n_samples = len(label_arr)

        # Weight of each class inversely proportional to its frequency
        class_weights = {int(cls): n_samples / cnt for cls, cnt in zip(classes, counts)}

        # Per-sample weight
        sample_weights = [class_weights[int(lbl)] for lbl in label_arr]
        sample_weights_tensor = torch.tensor(sample_weights, dtype=torch.float)

        return WeightedRandomSampler(
            weights=sample_weights_tensor,
            num_samples=n_samples,
            replacement=True,
        )

    # ── DataLoader info ───────────────────────────────────────────────────────

    @staticmethod
    def loader_info(loader: "DataLoader") -> Dict[str, Any]:
        """Return a summary dict describing a DataLoader.

        Args:
            loader: A configured PyTorch DataLoader.

        Returns:
            Dict with dataset size, batch size, number of batches, and worker count.
        """
        return {
            "n_samples": len(loader.dataset),
            "batch_size": loader.batch_size,
            "n_batches": len(loader),
            "num_workers": loader.num_workers,
            "shuffle": loader.dataset is not None,
        }

    # ── Utility ───────────────────────────────────────────────────────────────

    @staticmethod
    def _require_torch() -> None:
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "torch is required for ShieldDataLoader. "
                "Install it with: pip install torch"
            )
