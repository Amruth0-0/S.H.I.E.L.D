"""
feature_extractor.py
====================
S.H.I.E.L.D. Audio Feature Extraction

Extracts and caches audio feature representations required for Speech Emotion
Recognition (SER) model training.

Supported features
------------------
- MFCC        : 13 static + 13 delta + 13 delta-delta = 39 coefficients
- Mel Spectrogram : 128 mel-frequency bins (log-power)
- Chroma      : 12 pitch-class energy profiles

Features are saved as NumPy ``.npy`` files organized by type:

    datasets/features/
    ├── mfcc/
    ├── mel/
    └── chroma/
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

FeatureType = Literal["mfcc", "mel", "chroma"]

# ─── Optional import guard ────────────────────────────────────────────────────
try:
    import librosa

    _LIBROSA_AVAILABLE = True
except ImportError:  # pragma: no cover
    _LIBROSA_AVAILABLE = False
    logger.warning("librosa not installed. Feature extraction unavailable.")


# ─── FeatureExtractor ─────────────────────────────────────────────────────────


class FeatureExtractor:
    """Extract MFCC, Mel Spectrogram, and Chroma features from audio waveforms.

    All extracted features are 2-D arrays of shape ``(n_features, n_frames)``,
    suitable for input into convolutional or recurrent neural networks.

    Args:
        sample_rate: Sampling rate of input waveforms. Defaults to 16 000.
        n_mfcc: Number of MFCC coefficients (static). Defaults to 13.
        n_mels: Number of Mel frequency bins. Defaults to 128.
        n_chroma: Number of chroma bins. Defaults to 12.
        hop_length: STFT hop size. Defaults to 512.
        n_fft: FFT window size. Defaults to 2 048.
        include_delta: Include first-order delta MFCCs. Defaults to True.
        include_delta2: Include second-order delta MFCCs. Defaults to True.
        features_root: Root directory for cached ``.npy`` files.
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        n_mfcc: int = 13,
        n_mels: int = 128,
        n_chroma: int = 12,
        hop_length: int = 512,
        n_fft: int = 2_048,
        include_delta: bool = True,
        include_delta2: bool = True,
        features_root: str | Path = "datasets/features",
    ) -> None:
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.n_chroma = n_chroma
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.include_delta = include_delta
        self.include_delta2 = include_delta2
        self.features_root = Path(features_root)

        # Guard: delta-delta without delta-1 is mathematically undefined.
        if include_delta2 and not include_delta:
            raise ValueError(
                "include_delta2=True requires include_delta=True. "
                "Cannot compute second-order delta without first-order delta."
            )

        # Effective MFCC output depth: static + delta + delta-delta
        self.mfcc_depth = n_mfcc * (
            1 + int(include_delta) + int(include_delta2)
        )

    # ── Single-file API ───────────────────────────────────────────────────────

    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features including delta and delta-delta.

        Returns:
            Array of shape ``(n_mfcc * depth, n_frames)`` where depth is 1, 2, or 3
            depending on ``include_delta`` and ``include_delta2``.
        """
        self._require_librosa()
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        parts = [mfcc]
        if self.include_delta:
            parts.append(librosa.feature.delta(mfcc, order=1))
        if self.include_delta2:
            parts.append(librosa.feature.delta(mfcc, order=2))
        return np.concatenate(parts, axis=0).astype(np.float32)

    def extract_mel(self, audio: np.ndarray) -> np.ndarray:
        """Extract log-power Mel Spectrogram.

        Returns:
            Array of shape ``(n_mels, n_frames)``.
        """
        self._require_librosa()
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
        return log_mel.astype(np.float32)

    def extract_chroma(self, audio: np.ndarray) -> np.ndarray:
        """Extract chroma (pitch-class) features.

        Returns:
            Array of shape ``(n_chroma, n_frames)``.
        """
        self._require_librosa()
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=self.sample_rate,
            n_chroma=self.n_chroma,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        return chroma.astype(np.float32)

    def extract_all(
        self, audio: np.ndarray
    ) -> Dict[FeatureType, np.ndarray]:
        """Extract all three feature types at once.

        Returns:
            Dictionary with keys ``'mfcc'``, ``'mel'``, ``'chroma'``.
        """
        return {
            "mfcc": self.extract_mfcc(audio),
            "mel": self.extract_mel(audio),
            "chroma": self.extract_chroma(audio),
        }

    # ── Disk caching ─────────────────────────────────────────────────────────

    def save_feature(
        self,
        feature: np.ndarray,
        feature_type: FeatureType,
        filename: str,
    ) -> Path:
        """Save a feature array to ``features_root/<feature_type>/<filename>.npy``.

        Args:
            feature: 2-D NumPy array.
            feature_type: One of ``'mfcc'``, ``'mel'``, ``'chroma'``.
            filename: Stem name (no extension).

        Returns:
            Path to the saved ``.npy`` file.
        """
        out_dir = self.features_root / feature_type
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{filename}.npy"
        np.save(str(out_path), feature)
        logger.debug("Saved %s feature: %s", feature_type, out_path)
        return out_path

    def load_feature(
        self,
        feature_type: FeatureType,
        filename: str,
    ) -> np.ndarray:
        """Load a cached feature array.

        Args:
            feature_type: One of ``'mfcc'``, ``'mel'``, ``'chroma'``.
            filename: Stem name (no extension).

        Returns:
            Loaded NumPy array.

        Raises:
            FileNotFoundError: If the cache file does not exist.
        """
        path = self.features_root / feature_type / f"{filename}.npy"
        if not path.exists():
            raise FileNotFoundError(
                f"Feature cache not found: {path}. "
                "Run preprocessing pipeline first."
            )
        return np.load(str(path))

    def is_cached(self, feature_type: FeatureType, filename: str) -> bool:
        """Return True if the feature file is already cached on disk."""
        path = self.features_root / feature_type / f"{filename}.npy"
        return path.exists()

    # ── Batch processing ─────────────────────────────────────────────────────

    def process_dataset(
        self,
        manifest: List[Dict],
        audio_loader,
        feature_types: Optional[List[FeatureType]] = None,
        overwrite: bool = False,
    ) -> Dict[str, int]:
        """Extract and cache features for every sample in a manifest.

        Args:
            manifest: List of dicts, each containing at least ``'sample_id'``
                      and ``'processed_path'`` keys.
            audio_loader: Callable ``(path) -> np.ndarray`` that returns a
                          preprocessed waveform.
            feature_types: Feature types to extract. Defaults to all three.
            overwrite: Re-extract even if the cache already exists.

        Returns:
            Dictionary with counts of ``'processed'``, ``'skipped'``, and ``'failed'`` samples.
        """
        feature_types = feature_types or ["mfcc", "mel", "chroma"]
        counts = {"processed": 0, "skipped": 0, "failed": 0}

        for record in manifest:
            sample_id: str = record["sample_id"]
            audio_path: str = record["processed_path"]

            # Check if all requested features are already cached
            if not overwrite and all(
                self.is_cached(ft, sample_id) for ft in feature_types
            ):
                counts["skipped"] += 1
                continue

            try:
                audio_path: str = record["processed_path"]
                audio = audio_loader(audio_path)
                for ft in feature_types:
                    extractor_fn = getattr(self, f"extract_{ft}")
                    feature = extractor_fn(audio)
                    self.save_feature(feature, ft, sample_id)
                counts["processed"] += 1
            except KeyError as exc:
                logger.error(
                    "Missing key in manifest record for '%s': %s — record keys: %s",
                    sample_id, exc, list(record.keys()),
                )
                counts["failed"] += 1
            except Exception as exc:  # noqa: BLE001
                logger.error("Feature extraction failed for %s: %s", sample_id, exc)
                counts["failed"] += 1

        logger.info(
            "Feature extraction complete — processed: %d, skipped: %d, failed: %d",
            counts["processed"],
            counts["skipped"],
            counts["failed"],
        )
        return counts

    # ── Statistics ────────────────────────────────────────────────────────────

    def expected_shape(
        self,
        feature_type: FeatureType,
        audio_length: int,
    ) -> Tuple[int, int]:
        """Return the expected ``(n_features, n_frames)`` shape for a given audio length.

        Uses librosa's default ``center=True`` frame convention, which pads the
        signal by ``n_fft // 2`` on each side before framing::

            n_frames = 1 + audio_length // hop_length

        Args:
            feature_type: One of ``'mfcc'``, ``'mel'``, ``'chroma'``.
            audio_length: Number of audio samples.

        Returns:
            ``(n_features, n_frames)`` tuple.
        """
        # librosa pads by n_fft//2 on each side when center=True (the default),
        # so the effective padded length is audio_length + n_fft and the
        # frame count simplifies to: 1 + audio_length // hop_length
        n_frames = 1 + audio_length // self.hop_length
        n_features = {
            "mfcc": self.mfcc_depth,
            "mel": self.n_mels,
            "chroma": self.n_chroma,
        }[feature_type]
        return (n_features, n_frames)

    def compute_stats(
        self, feature_type: FeatureType
    ) -> Dict[str, float]:
        """Compute global mean and standard deviation across all cached features.

        This is useful for per-feature normalization during model training.

        Args:
            feature_type: The feature type to compute statistics for.

        Returns:
            Dictionary with ``'mean'`` and ``'std'`` keys.
        """
        cache_dir = self.features_root / feature_type
        files = list(cache_dir.glob("*.npy"))
        if not files:
            raise FileNotFoundError(
                f"No cached features found in {cache_dir}. "
                "Run the preprocessing pipeline first."
            )

        all_data: List[np.ndarray] = []
        for f in files:
            arr = np.load(str(f))
            all_data.append(arr.ravel())

        combined = np.concatenate(all_data)
        # ddof=0 (population std) is correct for feature normalization —
        # do NOT change to ddof=1 (sample std).
        stats = {"mean": float(combined.mean()), "std": float(combined.std(ddof=0))}

        # Persist statistics to JSON for reproducibility
        stats_path = self.features_root / f"{feature_type}_stats.json"
        with open(stats_path, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)
        logger.info(
            "%s stats — mean: %.4f, std: %.4f", feature_type, stats["mean"], stats["std"]
        )
        return stats

    # ── Utility ───────────────────────────────────────────────────────────────

    @staticmethod
    def audio_id(path: str | Path) -> str:
        """Generate a stable, filesystem-safe identifier from an audio file path.

        Uses a 12-character prefix of the SHA-256 hash of the resolved path to
        guarantee uniqueness without exposing the full path.

        Args:
            path: Absolute or relative path to the audio file.

        Returns:
            Stem-based identifier with a hash suffix, e.g. ``"mysample_a1b2c3d4e5f6"``.
        """
        path = Path(path).resolve()
        stem = path.stem[:64]  # Keep original stem for readability
        digest = hashlib.sha256(str(path).encode()).hexdigest()[:12]
        return f"{stem}_{digest}"

    @staticmethod
    def _require_librosa() -> None:
        if not _LIBROSA_AVAILABLE:
            raise ImportError(
                "librosa is required for feature extraction. "
                "Install it with: pip install librosa"
            )
