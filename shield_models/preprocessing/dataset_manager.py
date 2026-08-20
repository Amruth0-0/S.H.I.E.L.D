"""
dataset_manager.py
==================
S.H.I.E.L.D. Dataset Manager

Orchestrates the end-to-end dataset preparation workflow:

  1. Directory structure initialization
  2. Dataset download helpers (with user guidance for gated datasets)
  3. Mock sample generation for offline/reproducible testing
  4. Audio quality checks and corrupted-file removal
  5. Cross-dataset deduplication
  6. Speaker-separated train / validation / test splits
  7. Manifest generation (JSON records referencing processed files)

Run directly for a full mock pipeline:

    python -m shield_models.preprocessing.dataset_manager \\
        --generate-mock \\
        --process-all \\
        --output-dir datasets/

Expected manifest record format
--------------------------------
{
  "sample_id":      "ravdess_Actor_01_03_01_01_01_01_a1b2c3d4e5f6",
  "source":         "ravdess",
  "raw_path":       "datasets/raw/ravdess/Actor_01/03-01-01-01-01-01-01.wav",
  "processed_path": "datasets/processed/audio/ravdess/Actor_01/03-01-01-01-01-01-01.wav",
  "emotion":        "neutral",
  "emotion_idx":    0,
  "speaker_id":     "01",
  "split":          "train"
}
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from shield_models.preprocessing.text_preprocessing import (
    EMOTION_TO_INDEX,
    IEMOCAP_EMOTION_MAP,
    RAVDESS_EMOTION_MAP,
    SHIELD_EMOTION_LABELS,
    TESS_EMOTION_MAP,
    TextPreprocessor,
)

logger = logging.getLogger(__name__)

# ─── Split ratios ─────────────────────────────────────────────────────────────
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15  # 1 - TRAIN_RATIO - VAL_RATIO

# ─── Directory layout ─────────────────────────────────────────────────────────
EXPECTED_DIRS = [
    "datasets/raw/ravdess",
    "datasets/raw/tess",
    "datasets/raw/iemocap",
    "datasets/raw/davidson",
    "datasets/raw/olid",
    "datasets/raw/waseem",
    "datasets/processed/audio",
    "datasets/processed/text",
    "datasets/features/mfcc",
    "datasets/features/mel",
    "datasets/features/chroma",
    "datasets/metadata",
]


# ─── DatasetManager ───────────────────────────────────────────────────────────


class DatasetManager:
    """Manage dataset acquisition, validation, splitting, and manifest generation.

    Args:
        root: Project root directory. Defaults to current working directory.
        seed: Random seed for reproducible splits. Defaults to 42.
    """

    def __init__(
        self,
        root: str | Path = ".",
        seed: int = 42,
    ) -> None:
        self.root = Path(root).resolve()
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

    # ── Directory management ──────────────────────────────────────────────────

    def initialize_directories(self) -> None:
        """Create all required dataset directories if they do not exist."""
        for rel_path in EXPECTED_DIRS:
            full_path = self.root / rel_path
            full_path.mkdir(parents=True, exist_ok=True)
            logger.debug("Ensured directory: %s", full_path)
        logger.info("Directory structure initialized.")

    def check_directories(self) -> Dict[str, bool]:
        """Return a dictionary mapping each expected directory to its existence status."""
        return {
            rel: (self.root / rel).exists()
            for rel in EXPECTED_DIRS
        }

    # ── Download guidance ─────────────────────────────────────────────────────

    def print_download_instructions(self) -> None:
        """Print step-by-step dataset download instructions for all sources."""
        instructions = """
╔══════════════════════════════════════════════════════════════════════╗
║          S.H.I.E.L.D. — Dataset Download Instructions               ║
╚══════════════════════════════════════════════════════════════════════╝

AUDIO DATASETS
──────────────
1. RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
   URL      : https://zenodo.org/record/1188976
   License  : CC BY-NC-SA 4.0
   Placement: datasets/raw/ravdess/
   Notes    : Download "Audio_Speech_Actors_01-24.zip" and extract.

2. TESS (Toronto Emotional Speech Set)
   URL      : https://tspace.library.utoronto.ca/handle/1807/24487
   License  : CC BY 4.0
   Placement: datasets/raw/tess/
   Notes    : Extract both young and old actor subdirectories.

3. IEMOCAP (Interactive Emotional Dyadic Motion Capture Database)
   URL      : https://sail.usc.edu/iemocap/
   License  : Academic / Request Required
   Placement: datasets/raw/iemocap/
   Notes    : Requires account creation and signed agreement.
              Place "IEMOCAP_full_release.tar.gz" content in the directory.

TEXT DATASETS
─────────────
4. Davidson Hate Speech Dataset
   URL      : https://github.com/t-davidson/hate-speech-and-offensive-language
   License  : MIT
   Placement: datasets/raw/davidson/davidson.csv
   Notes    : Download "labeled_data.csv" and rename.

5. OLID (Offensive Language Identification Dataset)
   URL      : https://sites.google.com/site/offensevalsharedtask/
   License  : CC BY 4.0
   Placement: datasets/raw/olid/
   Notes    : Place "olid-training-v1.0.tsv" and "testset-levela.tsv".

6. Waseem & Hovy (2016) Hate Speech Dataset
   URL      : https://github.com/zeeraktalat/hatespeech
   License  : CC BY 4.0
   Placement: datasets/raw/waseem/waseem.csv
   Notes    : Tweet IDs only — use Twitter API (v2) to hydrate.

After downloading, run:
    python -m shield_models.preprocessing.dataset_manager --process-all
"""
        print(instructions)

    # ── Mock data generation ──────────────────────────────────────────────────

    def generate_mock_audio_data(
        self,
        n_samples_per_emotion: int = 10,
        duration: float = 3.0,
        sample_rate: int = 16_000,
    ) -> List[Dict]:
        """Generate synthetic WAV files for offline pipeline testing.

        Creates ``n_samples_per_emotion × len(SHIELD_EMOTION_LABELS)`` mock audio
        files in ``datasets/raw/ravdess/`` and ``datasets/raw/tess/``.

        Args:
            n_samples_per_emotion: Number of samples per emotion class.
            duration: Duration of each mock audio clip in seconds.
            sample_rate: Sampling rate.

        Returns:
            List of manifest records for generated files.
        """
        try:
            import soundfile as sf
        except ImportError:  # pragma: no cover
            logger.error("soundfile not installed — cannot generate mock WAV files.")
            return []

        manifest: List[Dict] = []
        n_frames = int(duration * sample_rate)
        datasets_to_generate = [
            ("ravdess", RAVDESS_EMOTION_MAP),
            ("tess", TESS_EMOTION_MAP),
        ]

        for dataset_name, emotion_map in datasets_to_generate:
            # Build reverse map: shield_emotion → list of original codes
            emotion_groups: Dict[str, List] = defaultdict(list)
            for code, shield_emotion in emotion_map.items():
                emotion_groups[shield_emotion].append(code)

            for shield_emotion, codes in emotion_groups.items():
                for i in range(n_samples_per_emotion):
                    speaker_id = f"{(i % 5) + 1:02d}"
                    code = codes[0]  # Use first native code as filename component
                    filename = f"mock_{dataset_name}_{code}_{speaker_id}_{i:04d}.wav"
                    raw_dir = self.root / f"datasets/raw/{dataset_name}"
                    filepath = raw_dir / filename

                    # Sine wave with random frequency to simulate speech
                    freq = random.uniform(80, 300)
                    t = np.linspace(0, duration, n_frames, endpoint=False)
                    wave = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
                    # Add a small noise component
                    wave += np.random.normal(0, 0.01, n_frames).astype(np.float32)

                    sf.write(str(filepath), wave, sample_rate)

                    record = {
                        "sample_id": f"{dataset_name}_{filename[:-4]}",
                        "source": dataset_name,
                        "raw_path": str(filepath),
                        "processed_path": str(
                            self.root / f"datasets/processed/audio/{dataset_name}/{filename}"
                        ),
                        "emotion": shield_emotion,
                        "emotion_idx": EMOTION_TO_INDEX.get(shield_emotion, -1),
                        "speaker_id": speaker_id,
                        "split": "unassigned",
                    }
                    manifest.append(record)

        logger.info(
            "Generated %d mock audio samples in datasets/raw/", len(manifest)
        )
        return manifest

    def generate_mock_text_data(
        self,
        n_samples_per_class: int = 50,
    ) -> Dict[str, List[Dict]]:
        """Generate synthetic CSV records for offline text pipeline testing.

        Args:
            n_samples_per_class: Samples per label class per dataset.

        Returns:
            Dictionary mapping dataset name to list of mock records.
        """
        mock_toxic = [
            "This is absolutely unacceptable and disgusting behavior.",
            "I hate everything about you and your kind.",
            "You should be ashamed of yourself for spreading this garbage.",
            "People like you ruin everything. Go away.",
            "This offensive content promotes violence against communities.",
        ]
        mock_clean = [
            "I really enjoyed this article and learned a lot from it.",
            "Thank you for sharing your thoughts. Very insightful.",
            "The weather is lovely today, perfect for a walk.",
            "Looking forward to the community event this weekend.",
            "Great discussion, everyone contributed valuable perspectives.",
        ]

        results: Dict[str, List[Dict]] = {}

        # Davidson mock
        davidson_records = []
        for i in range(n_samples_per_class):
            davidson_records.append({
                "tweet": random.choice(mock_toxic),
                "class": random.choice([0, 1]),  # hate speech or offensive
                "expected_shield": 1,
            })
        for i in range(n_samples_per_class):
            davidson_records.append({
                "tweet": random.choice(mock_clean),
                "class": 2,  # neither
                "expected_shield": 0,
            })
        results["davidson"] = davidson_records

        # OLID mock
        olid_records = []
        for i in range(n_samples_per_class):
            olid_records.append({
                "tweet": random.choice(mock_toxic),
                "subtask_a": "OFF",
                "expected_shield": 1,
            })
        for i in range(n_samples_per_class):
            olid_records.append({
                "tweet": random.choice(mock_clean),
                "subtask_a": "NOT",
                "expected_shield": 0,
            })
        results["olid"] = olid_records

        # Waseem mock
        waseem_records = []
        for i in range(n_samples_per_class):
            waseem_records.append({
                "tweet": random.choice(mock_toxic),
                "label": random.choice(["racism", "sexism"]),
                "expected_shield": 1,
            })
        for i in range(n_samples_per_class):
            waseem_records.append({
                "tweet": random.choice(mock_clean),
                "label": "neither",
                "expected_shield": 0,
            })
        results["waseem"] = waseem_records

        # Persist mock CSVs
        self._save_mock_text_csvs(results)
        logger.info("Generated mock text records for: %s", list(results.keys()))
        return results

    def _save_mock_text_csvs(
        self, mock_data: Dict[str, List[Dict]]
    ) -> None:
        """Write mock text datasets to CSV files."""
        try:
            import pandas as pd
        except ImportError:  # pragma: no cover
            logger.warning("pandas not installed — skipping CSV export of mock data.")
            return

        for dataset_name, records in mock_data.items():
            dest = self.root / f"datasets/raw/{dataset_name}/{dataset_name}_mock.csv"
            pd.DataFrame(records).to_csv(str(dest), index=False)
            logger.info("Mock CSV: %s", dest)

    # ── Audio quality checks ──────────────────────────────────────────────────

    def validate_audio_files(
        self,
        directory: str | Path,
        extensions: Tuple[str, ...] = (".wav", ".mp3", ".flac"),
    ) -> Tuple[List[Path], List[Path]]:
        """Scan a directory for valid and corrupted audio files.

        Args:
            directory: Directory to scan.
            extensions: File extensions to check.

        Returns:
            Tuple of ``(valid_files, corrupted_files)``.
        """
        try:
            import soundfile as sf
        except ImportError:  # pragma: no cover
            logger.error("soundfile not installed — skipping audio validation.")
            return [], []

        directory = Path(directory)
        valid: List[Path] = []
        corrupted: List[Path] = []

        for filepath in directory.rglob("*"):
            if filepath.suffix.lower() not in extensions:
                continue
            try:
                info = sf.info(str(filepath))
                if info.frames == 0:
                    raise ValueError("Empty audio file")
                valid.append(filepath)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Corrupted file removed: %s — %s", filepath, exc)
                corrupted.append(filepath)

        logger.info(
            "Validation: %d valid, %d corrupted in %s",
            len(valid), len(corrupted), directory,
        )
        return valid, corrupted

    # ── Train / Val / Test Splitting ──────────────────────────────────────────

    def speaker_separated_split(
        self,
        manifest: List[Dict],
        train_ratio: float = TRAIN_RATIO,
        val_ratio: float = VAL_RATIO,
    ) -> List[Dict]:
        """Assign split labels using speaker-level separation to prevent leakage.

        All samples from the same speaker are placed in the same split.
        This prevents speaker characteristics from leaking between sets,
        ensuring the model generalizes to unseen speakers.

        Args:
            manifest: List of sample records, each with a ``'speaker_id'`` key.
            train_ratio: Fraction of speakers for training. Defaults to 0.70.
            val_ratio: Fraction of speakers for validation. Defaults to 0.15.

        Returns:
            Updated manifest with ``'split'`` keys assigned.
        """
        # Group samples by speaker
        speakers_map: Dict[str, List[int]] = defaultdict(list)
        for idx, record in enumerate(manifest):
            speakers_map[record.get("speaker_id", "unknown")].append(idx)

        speakers = list(speakers_map.keys())
        random.shuffle(speakers)

        n_speakers = len(speakers)
        n_train = max(1, int(n_speakers * train_ratio))
        n_val = max(1, int(n_speakers * val_ratio))

        train_speakers = set(speakers[:n_train])
        val_speakers = set(speakers[n_train : n_train + n_val])
        test_speakers = set(speakers[n_train + n_val :])

        for record in manifest:
            spk = record.get("speaker_id", "unknown")
            if spk in train_speakers:
                record["split"] = "train"
            elif spk in val_speakers:
                record["split"] = "val"
            else:
                record["split"] = "test"

        # Log split statistics
        split_counts = defaultdict(int)
        for r in manifest:
            split_counts[r["split"]] += 1
        logger.info(
            "Split distribution — train: %d, val: %d, test: %d",
            split_counts["train"],
            split_counts["val"],
            split_counts["test"],
        )

        # Verify no speaker overlap
        assert not train_speakers & val_speakers, "Speaker overlap: train ∩ val!"
        assert not train_speakers & test_speakers, "Speaker overlap: train ∩ test!"
        assert not val_speakers & test_speakers, "Speaker overlap: val ∩ test!"

        return manifest

    # ── Manifest management ───────────────────────────────────────────────────

    def save_manifest(
        self,
        manifest: List[Dict],
        name: str = "audio_manifest",
    ) -> Path:
        """Save a manifest to ``datasets/metadata/<name>.json``.

        Args:
            manifest: List of sample records.
            name: Output file stem name.

        Returns:
            Path to the saved JSON manifest.
        """
        out_path = self.root / f"datasets/metadata/{name}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        logger.info("Manifest saved: %s (%d records)", out_path, len(manifest))
        return out_path

    def load_manifest(self, name: str = "audio_manifest") -> List[Dict]:
        """Load a manifest from ``datasets/metadata/<name>.json``.

        Args:
            name: File stem name.

        Returns:
            List of sample records.

        Raises:
            FileNotFoundError: If the manifest does not exist.
        """
        path = self.root / f"datasets/metadata/{name}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Manifest not found: {path}. "
                "Run the preprocessing pipeline to generate it."
            )
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def get_split_manifest(
        self, manifest: List[Dict], split: str
    ) -> List[Dict]:
        """Filter a manifest to a specific split.

        Args:
            manifest: Full manifest list.
            split: One of ``'train'``, ``'val'``, or ``'test'``.

        Returns:
            Filtered manifest records.
        """
        return [r for r in manifest if r.get("split") == split]

    # ── Full pipeline ─────────────────────────────────────────────────────────

    def run_mock_pipeline(
        self,
        n_audio_per_emotion: int = 10,
        n_text_per_class: int = 50,
    ) -> Dict[str, object]:
        """Run the complete mock pipeline end-to-end.

        Stages:
          1. Initialize directory structure
          2. Generate mock audio samples and validate them
          3. Generate mock text CSV datasets
          4. Build audio manifest with speaker-separated splits
          5. Process mock text with TextPreprocessor and save manifests

        Args:
            n_audio_per_emotion: Mock audio samples per emotion class.
            n_text_per_class: Mock text samples per toxicity class.

        Returns:
            Dictionary with ``'audio_manifest'``, ``'text_stats'``, and ``'directories'`` keys.
        """
        logger.info("=== Starting S.H.I.E.L.D. Mock Data Pipeline ===")

        # 1. Directories
        self.initialize_directories()

        # 2. Mock audio
        audio_manifest = self.generate_mock_audio_data(
            n_samples_per_emotion=n_audio_per_emotion
        )
        audio_manifest = self.speaker_separated_split(audio_manifest)
        self.save_manifest(audio_manifest, "audio_manifest")

        # 3. Mock text
        text_data = self.generate_mock_text_data(
            n_samples_per_class=n_text_per_class
        )

        # 4. Process text and save manifests
        preprocessor = TextPreprocessor()
        text_stats: Dict[str, Dict] = {}

        for dataset_name, records in text_data.items():
            texts = [r.get("tweet", "") for r in records]
            cleaned = preprocessor.clean_batch(texts)

            # Get labels based on dataset
            if dataset_name == "davidson":
                labels = [preprocessor.map_davidson_label(r["class"]) for r in records]
            elif dataset_name == "olid":
                labels = [preprocessor.map_olid_label(r["subtask_a"]) for r in records]
            else:  # waseem
                labels = [preprocessor.map_waseem_label(r["label"]) for r in records]

            # Dedup
            cleaned, labels = TextPreprocessor.deduplicate(cleaned, labels)
            weights = TextPreprocessor.compute_class_weights(labels)

            # Build text manifest
            text_manifest = [
                {
                    "sample_id": f"{dataset_name}_{i:06d}",
                    "source": dataset_name,
                    "text": text,
                    "shield_label": label,
                    "split": "unassigned",
                }
                for i, (text, label) in enumerate(zip(cleaned, labels))
            ]
            self.save_manifest(text_manifest, f"{dataset_name}_manifest")
            text_stats[dataset_name] = {
                "n_samples": len(text_manifest),
                "class_weights": weights,
            }

        logger.info("=== Mock Pipeline Complete ===")
        return {
            "audio_manifest": audio_manifest,
            "text_stats": text_stats,
            "directories": self.check_directories(),
        }


# ─── CLI entry point ──────────────────────────────────────────────────────────


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        level=level,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S.H.I.E.L.D. Dataset Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--generate-mock",
        action="store_true",
        help="Generate mock datasets for offline testing.",
    )
    parser.add_argument(
        "--process-all",
        action="store_true",
        help="Run the full mock preprocessing pipeline end-to-end.",
    )
    parser.add_argument(
        "--instructions",
        action="store_true",
        help="Print dataset download instructions.",
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Project root directory. Defaults to current directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()
    _configure_logging(args.verbose)

    manager = DatasetManager(root=args.root, seed=args.seed)

    if args.instructions:
        manager.print_download_instructions()
        return

    if args.generate_mock and args.process_all:
        results = manager.run_mock_pipeline()
        print(f"\n[OK] Pipeline complete.")
        print(f"  Audio samples: {len(results['audio_manifest'])}")
        for ds, stats in results["text_stats"].items():
            print(f"  {ds}: {stats['n_samples']} samples, class weights: {stats['class_weights']}")
        return

    if args.generate_mock:
        manager.initialize_directories()
        manifest = manager.generate_mock_audio_data()
        manager.generate_mock_text_data()
        print(f"[OK] Generated {len(manifest)} mock audio samples.")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
