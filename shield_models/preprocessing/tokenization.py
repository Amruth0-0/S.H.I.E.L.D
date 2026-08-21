"""
tokenization.py
===============
S.H.I.E.L.D. Transformer Tokenization Pipeline

Wraps HuggingFace AutoTokenizer to provide:
  - Dynamic padding
  - Attention mask generation
  - Configurable max token length with truncation
  - Disk caching of tokenized outputs for fast re-use

Usage
-----
    tokenizer = ShieldTokenizer(model_name="distilbert-base-uncased")
    encoded = tokenizer.encode("This is toxic content")
    tokenizer.save_cache(encoded_dataset, "datasets/processed/text/tokenized_cache.pt")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# ─── Optional imports ─────────────────────────────────────────────────────────
try:
    from transformers import AutoTokenizer, BatchEncoding
    _TRANSFORMERS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not installed. Tokenization unavailable.")

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False


# ─── ShieldTokenizer ──────────────────────────────────────────────────────────


class ShieldTokenizer:
    """Transformer-compatible tokenizer for toxicity detection inputs.

    Wraps HuggingFace ``AutoTokenizer`` with caching support.

    Args:
        model_name: HuggingFace model identifier or local path.
            Defaults to ``'distilbert-base-uncased'``.
        max_length: Maximum token sequence length. Defaults to 128.
        padding: Padding strategy passed to the tokenizer. Defaults to ``'max_length'``.
        truncation: Whether to truncate sequences. Defaults to True.
        return_tensors: Return type — ``'pt'`` for PyTorch tensors, ``None`` for lists.
            Defaults to ``None`` (lists) for compatibility.
    """

    DEFAULT_MODEL = "distilbert-base-uncased"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_length: int = 128,
        padding: Union[str, bool] = "max_length",
        truncation: bool = True,
        return_tensors: Optional[str] = None,
    ) -> None:
        self._require_transformers()
        self.model_name = model_name
        self.max_length = max_length
        self.padding = padding
        self.truncation = truncation
        self.return_tensors = return_tensors

        logger.info("Loading tokenizer: %s", model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)

    # ── Single-sample API ─────────────────────────────────────────────────────

    def encode(self, text: str) -> Dict[str, Any]:
        """Tokenize a single text sample.

        Args:
            text: Input text string.

        Returns:
            Dictionary with ``input_ids``, ``attention_mask``, and optionally
            ``token_type_ids`` depending on the model.
        """
        encoding = self._tokenizer(
            text,
            max_length=self.max_length,
            padding=self.padding,
            truncation=self.truncation,
            return_tensors=self.return_tensors,
        )
        return dict(encoding)

    def encode_batch(
        self,
        texts: List[str],
        return_tensors: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Tokenize a batch of text samples with dynamic padding.

        Dynamic padding pads each batch to the length of its longest sequence,
        which is more efficient than fixed ``max_length`` padding for training.

        Args:
            texts: List of input text strings.
            return_tensors: Override return type for this call. ``'pt'`` returns
                PyTorch tensors. ``None`` returns lists.

        Returns:
            Batch encoding dictionary.
        """
        rt = return_tensors if return_tensors is not None else self.return_tensors
        encoding = self._tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,           # dynamic: pad to longest in batch
            truncation=self.truncation,
            return_tensors=rt,
        )
        return dict(encoding)

    # ── Dataset tokenization ──────────────────────────────────────────────────

    def tokenize_dataset(
        self,
        texts: List[str],
        labels: Optional[List[int]] = None,
        batch_size: int = 256,
    ) -> List[Dict[str, Any]]:
        """Tokenize an entire dataset and return a list of per-sample dicts.

        Args:
            texts: List of cleaned text samples.
            labels: Optional list of corresponding integer labels.
            batch_size: Number of samples per internal tokenization batch.

        Returns:
            List of dicts, each containing tokenizer outputs plus optionally
            a ``'label'`` key.
        """
        results: List[Dict[str, Any]] = []
        n = len(texts)

        for start in range(0, n, batch_size):
            batch_texts = texts[start : start + batch_size]
            batch_labels = (
                labels[start : start + batch_size] if labels else None
            )
            encoding = self._tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding=self.padding,
                truncation=self.truncation,
                return_tensors=None,  # lists for per-sample iteration
            )

            for i, (ids, mask) in enumerate(
                zip(encoding["input_ids"], encoding["attention_mask"])
            ):
                record: Dict[str, Any] = {
                    "input_ids": ids,
                    "attention_mask": mask,
                }
                if "token_type_ids" in encoding:
                    record["token_type_ids"] = encoding["token_type_ids"][i]
                if batch_labels is not None:
                    record["label"] = batch_labels[i]
                results.append(record)

        logger.info("Tokenized %d samples", len(results))
        return results

    # ── Caching ───────────────────────────────────────────────────────────────

    def save_cache(
        self,
        tokenized: List[Dict[str, Any]],
        cache_path: str | Path,
    ) -> None:
        """Persist tokenized dataset to disk.

        Saves in PyTorch ``.pt`` format when torch is available, otherwise
        falls back to JSON.

        Args:
            tokenized: Output from ``tokenize_dataset()``.
            cache_path: Destination file path (extension determines format).
        """
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        if _TORCH_AVAILABLE and str(cache_path).endswith(".pt"):
            torch.save(tokenized, str(cache_path))
        else:
            json_path = cache_path.with_suffix(".json")
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump(tokenized, fh)
            cache_path = json_path

        logger.info("Tokenized cache saved: %s", cache_path)

    def load_cache(
        self, cache_path: str | Path
    ) -> List[Dict[str, Any]]:
        """Load a previously cached tokenized dataset.

        Args:
            cache_path: Path to the ``.pt`` or ``.json`` cache file.

        Returns:
            List of tokenized sample dicts.

        Raises:
            FileNotFoundError: If the cache file does not exist.
        """
        cache_path = Path(cache_path)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Tokenizer cache not found: {cache_path}. "
                "Run tokenize_dataset() and save_cache() first."
            )

        if _TORCH_AVAILABLE and str(cache_path).endswith(".pt"):
            return torch.load(str(cache_path), map_location="cpu")

        with open(cache_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def cache_exists(self, cache_path: str | Path) -> bool:
        """Return True if a cache file exists at ``cache_path``."""
        return Path(cache_path).exists()

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        """Return the vocabulary size of the underlying tokenizer."""
        return self._tokenizer.vocab_size

    @property
    def pad_token_id(self) -> Optional[int]:
        """Return the pad token ID."""
        return self._tokenizer.pad_token_id

    def get_config(self) -> Dict[str, Any]:
        """Return tokenizer configuration as a serializable dictionary."""
        return {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "padding": self.padding,
            "truncation": self.truncation,
            "vocab_size": self.vocab_size,
        }

    # ── Utility ───────────────────────────────────────────────────────────────

    @staticmethod
    def _require_transformers() -> None:
        if not _TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers is required for tokenization. "
                "Install it with: pip install transformers"
            )
