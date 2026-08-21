"""
text_dataset.py
===============
S.H.I.E.L.D. PyTorch TextDataset

A PyTorch Dataset for toxicity detection model training.

Supports two modes:
  1. Pre-tokenized mode: Loads tokenized data from a cached ``.pt`` / ``.json`` file.
  2. On-the-fly mode: Receives raw text + labels and tokenizes each sample on access.

Usage
-----
    from shield_models.data.text_dataset import TextDataset

    # Pre-tokenized mode
    train_ds = TextDataset.from_cache("datasets/processed/text/tokenized_train.pt")

    # On-the-fly mode
    train_ds = TextDataset(
        texts=train_texts,
        labels=train_labels,
        tokenizer=shield_tokenizer,
    )

    sample = train_ds[0]
    # sample["input_ids"]       → LongTensor (max_length,)
    # sample["attention_mask"]  → LongTensor (max_length,)
    # sample["label"]           → LongTensor (scalar)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

logger = logging.getLogger(__name__)

# ─── Optional imports ─────────────────────────────────────────────────────────
try:
    import torch
    from torch.utils.data import Dataset
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    Dataset = object  # type: ignore[assignment,misc]


# ─── TextDataset ──────────────────────────────────────────────────────────────


class TextDataset(Dataset):  # type: ignore[misc]
    """PyTorch Dataset for toxicity detection.

    In *pre-tokenized mode*, each item in ``tokenized_data`` must be a dict
    containing at least ``'input_ids'`` and ``'attention_mask'`` keys.

    In *on-the-fly mode*, ``texts`` and ``labels`` are required along with
    a ``tokenizer`` instance (e.g. ``ShieldTokenizer``).

    Args:
        tokenized_data: Pre-tokenized list of dicts (pre-tokenized mode).
        texts: Raw text strings (on-the-fly mode).
        labels: Integer labels aligned with ``texts`` (on-the-fly mode).
        tokenizer: ShieldTokenizer instance (on-the-fly mode).
        augment_fn: Optional callable ``(str) -> str`` for text augmentation.
        split: Human-readable split name stored in sample dicts.
    """

    def __init__(
        self,
        tokenized_data: Optional[List[Dict[str, Any]]] = None,
        texts: Optional[List[str]] = None,
        labels: Optional[List[int]] = None,
        tokenizer=None,
        augment_fn: Optional[Callable[[str], str]] = None,
        split: str = "unknown",
    ) -> None:
        self._require_torch()

        self.augment_fn = augment_fn
        self.split = split

        # Mode detection
        if tokenized_data is not None:
            self._mode = "pretokenized"
            self._data = tokenized_data
            logger.info(
                "TextDataset (%s, pre-tokenized): %d samples", split, len(self._data)
            )
        elif texts is not None and labels is not None:
            if len(texts) != len(labels):
                raise ValueError(
                    f"texts and labels must have the same length: "
                    f"{len(texts)} != {len(labels)}"
                )
            self._mode = "onthefly"
            self._texts = texts
            self._labels = labels
            self._tokenizer = tokenizer
            logger.info(
                "TextDataset (%s, on-the-fly): %d samples", split, len(texts)
            )
        else:
            raise ValueError(
                "Provide either 'tokenized_data' (pre-tokenized mode) "
                "or both 'texts' and 'labels' (on-the-fly mode)."
            )

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        if self._mode == "pretokenized":
            return len(self._data)
        return len(self._texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return a tokenized sample as a dict of tensors.

        Returns:
            Dict with keys:
              - ``'input_ids'``: LongTensor ``(seq_len,)``
              - ``'attention_mask'``: LongTensor ``(seq_len,)``
              - ``'token_type_ids'``: LongTensor ``(seq_len,)`` (if present)
              - ``'label'``: LongTensor scalar
        """
        if self._mode == "pretokenized":
            return self._getitem_pretokenized(idx)
        return self._getitem_onthefly(idx)

    # ── Pre-tokenized mode ────────────────────────────────────────────────────

    def _getitem_pretokenized(self, idx: int) -> Dict[str, Any]:
        record = self._data[idx]
        result: Dict[str, Any] = {}

        for key in ("input_ids", "attention_mask", "token_type_ids"):
            if key in record:
                val = record[key]
                if not isinstance(val, torch.Tensor):
                    val = torch.tensor(val, dtype=torch.long)
                result[key] = val

        label = record.get("label", 0)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        result["label"] = label

        return result

    # ── On-the-fly mode ───────────────────────────────────────────────────────

    def _getitem_onthefly(self, idx: int) -> Dict[str, Any]:
        text = self._texts[idx]
        label = self._labels[idx]

        # Optional augmentation
        if self.augment_fn is not None:
            text = self.augment_fn(text)

        if self._tokenizer is None:
            raise RuntimeError(
                "A tokenizer must be provided in on-the-fly mode."
            )

        encoding = self._tokenizer.encode(text)
        result: Dict[str, Any] = {}

        for key in ("input_ids", "attention_mask", "token_type_ids"):
            if key in encoding:
                val = encoding[key]
                if not isinstance(val, torch.Tensor):
                    val = torch.tensor(val, dtype=torch.long)
                result[key] = val

        result["label"] = torch.tensor(label, dtype=torch.long)
        return result

    # ── Factory methods ───────────────────────────────────────────────────────

    @classmethod
    def from_cache(
        cls,
        cache_path: str | Path,
        split: str = "unknown",
        **kwargs,
    ) -> "TextDataset":
        """Load a pre-tokenized dataset from a ``.pt`` or ``.json`` cache file.

        Args:
            cache_path: Path to the cache file produced by ``ShieldTokenizer.save_cache()``.
            split: Human-readable split label.

        Returns:
            ``TextDataset`` in pre-tokenized mode.
        """
        cache_path = Path(cache_path)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Cache file not found: {cache_path}. "
                "Run ShieldTokenizer.tokenize_dataset() and save_cache() first."
            )

        if _TORCH_AVAILABLE and str(cache_path).endswith(".pt"):
            data = torch.load(str(cache_path), map_location="cpu")
        else:
            with open(cache_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)

        return cls(tokenized_data=data, split=split, **kwargs)

    @classmethod
    def from_manifest(
        cls,
        manifest: List[Dict],
        tokenizer,
        split: Optional[str] = None,
        augment: bool = False,
        augment_fn: Optional[Callable[[str], str]] = None,
    ) -> "TextDataset":
        """Build a TextDataset from a text manifest list.

        Args:
            manifest: List of manifest dicts with ``'text'`` and ``'shield_label'`` keys.
            tokenizer: ShieldTokenizer instance.
            split: If provided, filter records by this split.
            augment: Whether to apply text augmentation. Defaults to False.
            augment_fn: Custom augmentation function.

        Returns:
            ``TextDataset`` in on-the-fly mode.
        """
        if split is not None:
            records = [r for r in manifest if r.get("split") == split]
        else:
            records = list(manifest)

        texts = [r["text"] for r in records]
        labels = [int(r["shield_label"]) for r in records]

        actual_augment_fn = augment_fn if augment else None

        return cls(
            texts=texts,
            labels=labels,
            tokenizer=tokenizer,
            augment_fn=actual_augment_fn,
            split=split or "all",
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def n_classes(self) -> int:
        """Return the number of unique label classes."""
        if self._mode == "pretokenized":
            return len({r.get("label", 0) for r in self._data})
        return len(set(self._labels))

    @property
    def class_counts(self) -> Dict[int, int]:
        """Return a dict mapping label to count."""
        if self._mode == "pretokenized":
            labels = [r.get("label", 0) for r in self._data]
        else:
            labels = self._labels
        counts: Dict[int, int] = {}
        for lbl in labels:
            lbl = int(lbl) if not isinstance(lbl, int) else lbl
            counts[lbl] = counts.get(lbl, 0) + 1
        return counts

    # ── Utility ───────────────────────────────────────────────────────────────

    @staticmethod
    def _require_torch() -> None:
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "torch is required for TextDataset. "
                "Install it with: pip install torch"
            )

    def __repr__(self) -> str:
        return (
            f"TextDataset("
            f"split='{self.split}', "
            f"mode='{self._mode}', "
            f"n_samples={len(self)})"
        )
