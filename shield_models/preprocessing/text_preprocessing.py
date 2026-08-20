"""
text_preprocessing.py
======================
S.H.I.E.L.D. Text Preprocessing Pipeline

Handles all text normalization, cleaning, label unification, deduplication, and
data augmentation for toxicity detection model training.

Unified Toxicity Label Schema (Phase 1 — Binary)
-------------------------------------------------
All raw dataset labels are mapped to:
  0 → non_toxic
  1 → toxic

Dataset-specific label mappings
--------------------------------
Davidson et al. (2017)
  0 = hate_speech        → 1 (toxic)
  1 = offensive_language → 1 (toxic)
  2 = neither            → 0 (non_toxic)

OLID — Offensive Language Identification Dataset
  OFF → 1 (toxic)
  NOT → 0 (non_toxic)

Waseem & Hovy (2016)
  racism  → 1 (toxic)
  sexism  → 1 (toxic)
  neither → 0 (non_toxic)
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ─── Optional imports ─────────────────────────────────────────────────────────
try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PANDAS_AVAILABLE = False

try:
    import nltk
    from nltk.corpus import wordnet
    _NLTK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NLTK_AVAILABLE = False


# ─── Unified Label Taxonomies ─────────────────────────────────────────────────

# Binary toxicity label schema
UNIFIED_LABEL_SCHEMA: Dict[str, int] = {
    "toxic": 1,
    "non_toxic": 0,
}

# Per-dataset label maps → unified integer labels
DAVIDSON_LABEL_MAP: Dict[int, int] = {
    0: 1,  # hate_speech       → toxic
    1: 1,  # offensive_language → toxic
    2: 0,  # neither            → non_toxic
}

OLID_LABEL_MAP: Dict[str, int] = {
    "OFF": 1,  # offensive → toxic
    "NOT": 0,  # not offensive → non_toxic
}

WASEEM_LABEL_MAP: Dict[str, int] = {
    "racism": 1,   # → toxic
    "sexism": 1,   # → toxic
    "neither": 0,  # → non_toxic
}

# Unified SER emotion taxonomy (7 primary classes)
SHIELD_EMOTION_LABELS: List[str] = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]

RAVDESS_EMOTION_MAP: Dict[int, str] = {
    1: "neutral",
    2: "neutral",   # calm → neutral
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised",
}

TESS_EMOTION_MAP: Dict[str, str] = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fearful",
    "happy": "happy",
    "neutral": "neutral",
    "ps": "surprised",    # pleasant surprise
    "sad": "sad",
}

IEMOCAP_EMOTION_MAP: Dict[str, str] = {
    "neu": "neutral",
    "hap": "happy",
    "exc": "happy",      # excited → happy
    "sad": "sad",
    "ang": "angry",
    "fru": "angry",      # frustrated → angry
    "fea": "fearful",
    "dis": "disgust",
    "sur": "surprised",
    "oth": "neutral",    # other → neutral (fallback)
}

EMOTION_TO_INDEX: Dict[str, int] = {
    label: idx for idx, label in enumerate(SHIELD_EMOTION_LABELS)
}


# ─── TextPreprocessor ─────────────────────────────────────────────────────────


class TextPreprocessor:
    """Normalize, clean, and prepare text data for toxicity detection.

    Args:
        remove_urls: Strip URLs. Defaults to True.
        remove_mentions: Strip @user mentions. Defaults to True.
        handle_emojis: Replace emojis with ``<EMOJI>`` token. Defaults to True.
        remove_punctuation: Strip punctuation characters. Defaults to True.
        lowercase: Convert text to lowercase. Defaults to True.
        min_length: Drop samples shorter than this (in characters). Defaults to 3.
    """

    # Regex patterns compiled at class level for efficiency
    _URL_RE = re.compile(
        r"https?://\S+|www\.\S+|http\S+", re.IGNORECASE
    )
    _MENTION_RE = re.compile(r"@\w+")
    _HASHTAG_RE = re.compile(r"#(\w+)")
    _WHITESPACE_RE = re.compile(r"\s+")
    _PUNCT_RE = re.compile(r"[^\w\s]")
    # Emoji detection via Unicode category
    _EMOJI_RE = re.compile(
        "[\U00010000-\U0010ffff"
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251]+",
        flags=re.UNICODE,
    )

    def __init__(
        self,
        remove_urls: bool = True,
        remove_mentions: bool = True,
        handle_emojis: bool = True,
        remove_punctuation: bool = True,
        lowercase: bool = True,
        min_length: int = 3,
    ) -> None:
        self.remove_urls = remove_urls
        self.remove_mentions = remove_mentions
        self.handle_emojis = handle_emojis
        self.remove_punctuation = remove_punctuation
        self.lowercase = lowercase
        self.min_length = min_length

    # ── Text cleaning pipeline ────────────────────────────────────────────────

    def clean(self, text: str) -> str:
        """Apply the full normalization pipeline to a single text sample.

        Stages (in order):
          1. Unicode normalization (NFC)
          2. URL removal
          3. Mention removal
          4. Hashtag cleaning (keep the word, drop #)
          5. Emoji handling
          6. Punctuation removal
          7. Lowercasing
          8. Whitespace normalization and strip

        Args:
            text: Raw input text.

        Returns:
            Cleaned and normalized text string.
        """
        if not isinstance(text, str):
            return ""

        # 1. Unicode normalization
        text = unicodedata.normalize("NFC", text)

        # 2. URLs
        if self.remove_urls:
            text = self._URL_RE.sub(" ", text)

        # 3. @mentions
        if self.remove_mentions:
            text = self._MENTION_RE.sub(" ", text)

        # 4. Hashtags → keep word content
        text = self._HASHTAG_RE.sub(r"\1", text)

        # 5. Emojis
        if self.handle_emojis:
            text = self._EMOJI_RE.sub(" <EMOJI> ", text)

        # 6. Punctuation
        if self.remove_punctuation:
            text = self._PUNCT_RE.sub(" ", text)

        # 7. Lowercase
        if self.lowercase:
            text = text.lower()

        # 8. Collapse whitespace
        text = self._WHITESPACE_RE.sub(" ", text).strip()

        return text

    def is_valid(self, text: str) -> bool:
        """Return True if the cleaned text meets the minimum length requirement."""
        return len(text.strip()) >= self.min_length

    def clean_batch(self, texts: List[str]) -> List[str]:
        """Clean a list of text samples in a single pass."""
        return [self.clean(t) for t in texts]

    # ── Label mapping ─────────────────────────────────────────────────────────

    @staticmethod
    def map_davidson_label(raw_label: int) -> int:
        """Map Davidson et al. 3-class label to unified binary label.

        Args:
            raw_label: 0 (hate_speech), 1 (offensive_language), or 2 (neither).

        Returns:
            1 (toxic) or 0 (non_toxic).
        """
        return DAVIDSON_LABEL_MAP.get(int(raw_label), 0)

    @staticmethod
    def map_olid_label(raw_label: str) -> int:
        """Map OLID binary label to unified binary label.

        Args:
            raw_label: ``'OFF'`` or ``'NOT'``.

        Returns:
            1 (toxic) or 0 (non_toxic).
        """
        return OLID_LABEL_MAP.get(str(raw_label).strip().upper(), 0)

    @staticmethod
    def map_waseem_label(raw_label: str) -> int:
        """Map Waseem & Hovy label to unified binary label.

        Args:
            raw_label: ``'racism'``, ``'sexism'``, or ``'neither'``.

        Returns:
            1 (toxic) or 0 (non_toxic).
        """
        return WASEEM_LABEL_MAP.get(str(raw_label).strip().lower(), 0)

    # ── Deduplication ─────────────────────────────────────────────────────────

    @staticmethod
    def deduplicate(
        texts: List[str],
        labels: List[int],
        strategy: str = "exact",
    ) -> Tuple[List[str], List[int]]:
        """Remove duplicate text samples while preserving label alignment.

        Args:
            texts: List of (cleaned) text samples.
            labels: Corresponding label list.
            strategy: ``'exact'`` uses exact string hashing.
                      ``'hash8'`` uses 8-char SHA-256 prefix (near-duplicate).

        Returns:
            Tuple of ``(deduplicated_texts, deduplicated_labels)``.
        """
        seen: set = set()
        deduped_texts: List[str] = []
        deduped_labels: List[int] = []

        for text, label in zip(texts, labels):
            key = text if strategy == "exact" else hashlib.sha256(
                text.encode()
            ).hexdigest()[:8]
            if key not in seen:
                seen.add(key)
                deduped_texts.append(text)
                deduped_labels.append(label)

        removed = len(texts) - len(deduped_texts)
        logger.info("Deduplication removed %d / %d samples", removed, len(texts))
        return deduped_texts, deduped_labels

    # ── Class weighting ───────────────────────────────────────────────────────

    @staticmethod
    def compute_class_weights(labels: List[int]) -> Dict[int, float]:
        """Compute balanced class weights using the sklearn formula.

        ``W_c = N / (C * N_c)``

        Args:
            labels: List of integer class labels.

        Returns:
            Dictionary mapping class index to weight.
        """
        label_arr = np.array(labels)
        classes = np.unique(label_arr)
        n_samples = len(label_arr)
        n_classes = len(classes)
        weights: Dict[int, float] = {}

        for cls in classes:
            n_cls = np.sum(label_arr == cls)
            weights[int(cls)] = float(n_samples / (n_classes * n_cls))

        logger.info("Class weights: %s", weights)
        return weights

    # ── Text augmentation ─────────────────────────────────────────────────────

    def synonym_replacement(
        self,
        text: str,
        n_replacements: int = 2,
        seed: Optional[int] = None,
    ) -> str:
        """Replace up to ``n_replacements`` words with WordNet synonyms.

        Requires NLTK + wordnet corpus (``nltk.download('wordnet')``).

        Args:
            text: Cleaned input text.
            n_replacements: Maximum number of words to replace.
            seed: Optional random seed.

        Returns:
            Augmented text string (same if no synonyms found).
        """
        if not _NLTK_AVAILABLE:
            logger.warning(
                "nltk not installed. Returning original text without augmentation."
            )
            return text

        import random
        if seed is not None:
            random.seed(seed)

        words = text.split()
        indices = list(range(len(words)))
        random.shuffle(indices)
        replaced = 0

        for idx in indices:
            if replaced >= n_replacements:
                break
            word = words[idx]
            synsets = wordnet.synsets(word)
            synonyms = [
                lemma.name().replace("_", " ")
                for synset in synsets
                for lemma in synset.lemmas()
                if lemma.name().lower() != word.lower()
            ]
            if synonyms:
                words[idx] = random.choice(synonyms)
                replaced += 1

        return " ".join(words)

    # ── DataFrame helpers ─────────────────────────────────────────────────────

    def process_dataframe(
        self,
        df,
        text_col: str,
        label_col: str,
        dataset_name: str,
    ):
        """Clean a DataFrame in-place and add a unified ``shield_label`` column.

        Args:
            df: Pandas DataFrame.
            text_col: Column name containing raw text.
            label_col: Column name containing raw labels.
            dataset_name: One of ``'davidson'``, ``'olid'``, or ``'waseem'``.

        Returns:
            Cleaned DataFrame with ``cleaned_text`` and ``shield_label`` columns.
        """
        if not _PANDAS_AVAILABLE:
            raise ImportError("pandas is required for DataFrame processing.")

        df = df.copy()
        df["cleaned_text"] = df[text_col].apply(self.clean)

        # Drop invalid rows
        valid_mask = df["cleaned_text"].apply(self.is_valid)
        dropped = (~valid_mask).sum()
        if dropped:
            logger.info("Dropped %d invalid rows from %s", dropped, dataset_name)
        df = df[valid_mask].reset_index(drop=True)

        # Map labels
        mapper = {
            "davidson": self.map_davidson_label,
            "olid": self.map_olid_label,
            "waseem": self.map_waseem_label,
        }.get(dataset_name.lower())

        if mapper is None:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                "Supported: 'davidson', 'olid', 'waseem'."
            )

        df["shield_label"] = df[label_col].apply(mapper)
        return df
