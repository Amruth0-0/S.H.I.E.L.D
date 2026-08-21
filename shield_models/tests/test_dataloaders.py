"""
test_dataloaders.py
===================
Unit tests for S.H.I.E.L.D. dataset classes and ShieldDataLoader.

Tests use in-memory mock data and temporary directories to avoid
requiring real datasets or GPU hardware.

Run with:
    python -m pytest shield_models/tests/test_dataloaders.py -v
"""

import json
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _make_audio_manifest(n_samples: int = 20, n_speakers: int = 4) -> List[Dict]:
    """Create a synthetic audio manifest for testing."""
    from shield_models.preprocessing.text_preprocessing import SHIELD_EMOTION_LABELS, EMOTION_TO_INDEX

    manifest = []
    for i in range(n_samples):
        emotion = SHIELD_EMOTION_LABELS[i % len(SHIELD_EMOTION_LABELS)]
        speaker_id = f"{(i % n_speakers):02d}"
        manifest.append({
            "sample_id": f"mock_sample_{i:04d}",
            "source": "ravdess",
            "raw_path": f"datasets/raw/ravdess/mock_{i:04d}.wav",
            "processed_path": f"datasets/processed/audio/ravdess/mock_{i:04d}.wav",
            "emotion": emotion,
            "emotion_idx": EMOTION_TO_INDEX[emotion],
            "speaker_id": speaker_id,
            "split": "train" if i < 14 else ("val" if i < 17 else "test"),
        })
    return manifest


def _save_mock_features(
    manifest: List[Dict],
    features_root: Path,
    feature_type: str = "mfcc",
    shape: tuple = (39, 94),
) -> None:
    """Create dummy .npy feature files for all manifest samples."""
    out_dir = features_root / feature_type
    out_dir.mkdir(parents=True, exist_ok=True)
    for record in manifest:
        sample_id = record["sample_id"]
        arr = np.random.rand(*shape).astype(np.float32)
        np.save(str(out_dir / f"{sample_id}.npy"), arr)


def _make_text_manifest(n_samples: int = 20) -> List[Dict]:
    """Create a synthetic text manifest for testing."""
    manifest = []
    for i in range(n_samples):
        label = i % 2
        split = "train" if i < 14 else ("val" if i < 17 else "test")
        manifest.append({
            "sample_id": f"text_sample_{i:04d}",
            "source": "davidson",
            "text": f"This is mock text sample number {i} for testing.",
            "shield_label": label,
            "split": split,
        })
    return manifest


# ─── DatasetManager tests ─────────────────────────────────────────────────────


class TestDatasetManager:
    """Tests for DatasetManager."""

    def test_initialize_directories(self, tmp_path):
        from shield_models.preprocessing.dataset_manager import DatasetManager
        manager = DatasetManager(root=tmp_path)
        manager.initialize_directories()
        status = manager.check_directories()
        assert all(status.values()), f"Missing dirs: {[k for k, v in status.items() if not v]}"

    def test_check_directories_before_init(self, tmp_path):
        from shield_models.preprocessing.dataset_manager import DatasetManager
        manager = DatasetManager(root=tmp_path)
        status = manager.check_directories()
        # None should exist before initialization
        assert not any(status.values())

    def test_speaker_separated_split_no_overlap(self):
        """Train, val, and test splits must share no speaker IDs."""
        from shield_models.preprocessing.dataset_manager import DatasetManager
        manager = DatasetManager(seed=42)
        manifest = _make_audio_manifest(n_samples=40, n_speakers=10)
        manifest = manager.speaker_separated_split(manifest)

        train_speakers = {r["speaker_id"] for r in manifest if r["split"] == "train"}
        val_speakers = {r["speaker_id"] for r in manifest if r["split"] == "val"}
        test_speakers = {r["speaker_id"] for r in manifest if r["split"] == "test"}

        assert not train_speakers & val_speakers, "Speaker leak: train ∩ val"
        assert not train_speakers & test_speakers, "Speaker leak: train ∩ test"
        assert not val_speakers & test_speakers, "Speaker leak: val ∩ test"

    def test_speaker_separated_split_all_assigned(self):
        """Every record should receive a non-empty split assignment."""
        from shield_models.preprocessing.dataset_manager import DatasetManager
        manager = DatasetManager(seed=42)
        manifest = _make_audio_manifest(n_samples=30, n_speakers=6)
        manifest = manager.speaker_separated_split(manifest)
        for record in manifest:
            assert record["split"] in ("train", "val", "test"), (
                f"Unexpected split: {record['split']}"
            )

    def test_save_and_load_manifest(self, tmp_path):
        from shield_models.preprocessing.dataset_manager import DatasetManager
        manager = DatasetManager(root=tmp_path)
        manager.initialize_directories()
        manifest = _make_audio_manifest(n_samples=10)
        saved_path = manager.save_manifest(manifest, "test_manifest")
        loaded = manager.load_manifest("test_manifest")
        assert len(loaded) == len(manifest)
        assert loaded[0]["sample_id"] == manifest[0]["sample_id"]

    def test_get_split_manifest(self):
        from shield_models.preprocessing.dataset_manager import DatasetManager
        manager = DatasetManager()
        manifest = _make_audio_manifest(n_samples=20)
        # Manually assign splits
        for i, r in enumerate(manifest):
            r["split"] = "train" if i < 14 else ("val" if i < 17 else "test")

        train_split = manager.get_split_manifest(manifest, "train")
        val_split = manager.get_split_manifest(manifest, "val")
        test_split = manager.get_split_manifest(manifest, "test")

        assert all(r["split"] == "train" for r in train_split)
        assert all(r["split"] == "val" for r in val_split)
        assert all(r["split"] == "test" for r in test_split)
        assert len(train_split) + len(val_split) + len(test_split) == 20

    def test_manifest_not_found_raises(self, tmp_path):
        from shield_models.preprocessing.dataset_manager import DatasetManager
        manager = DatasetManager(root=tmp_path)
        manager.initialize_directories()
        with pytest.raises(FileNotFoundError):
            manager.load_manifest("nonexistent_manifest")


# ─── AudioDataset tests ───────────────────────────────────────────────────────


class TestAudioDataset:
    """Tests for AudioDataset class."""

    @pytest.fixture(autouse=True)
    def setup(self):
        try:
            import torch
            self._torch = torch
        except ImportError:
            pytest.skip("torch not installed")

    def test_len_matches_manifest(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        manifest = _make_audio_manifest(n_samples=20)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))

        train_manifest = [r for r in manifest if r["split"] == "train"]
        ds = AudioDataset(
            manifest=train_manifest,
            feature_type="mfcc",
            features_root=tmp_path,
        )
        assert len(ds) == len(train_manifest)

    def test_getitem_returns_correct_keys(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        manifest = _make_audio_manifest(n_samples=5)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))
        ds = AudioDataset(manifest=manifest, feature_type="mfcc", features_root=tmp_path)
        sample = ds[0]
        assert "feature" in sample
        assert "label" in sample
        assert "sample_id" in sample
        assert "emotion" in sample

    def test_feature_tensor_shape(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        manifest = _make_audio_manifest(n_samples=5)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))
        ds = AudioDataset(manifest=manifest, feature_type="mfcc", features_root=tmp_path)
        sample = ds[0]
        assert sample["feature"].shape == (39, 94)

    def test_label_is_long_tensor(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        manifest = _make_audio_manifest(n_samples=5)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))
        ds = AudioDataset(manifest=manifest, feature_type="mfcc", features_root=tmp_path)
        sample = ds[0]
        assert sample["label"].dtype == self._torch.long

    def test_split_filtering(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        manifest = _make_audio_manifest(n_samples=20)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))

        n_train = sum(1 for r in manifest if r["split"] == "train")
        ds = AudioDataset(
            manifest=manifest,
            feature_type="mfcc",
            features_root=tmp_path,
            split="train",
        )
        assert len(ds) == n_train

    def test_mel_feature_shape(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        manifest = _make_audio_manifest(n_samples=5)
        _save_mock_features(manifest, tmp_path, "mel", (128, 94))
        ds = AudioDataset(manifest=manifest, feature_type="mel", features_root=tmp_path)
        sample = ds[0]
        assert sample["feature"].shape == (128, 94)

    def test_chroma_feature_shape(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        manifest = _make_audio_manifest(n_samples=5)
        _save_mock_features(manifest, tmp_path, "chroma", (12, 94))
        ds = AudioDataset(manifest=manifest, feature_type="chroma", features_root=tmp_path)
        sample = ds[0]
        assert sample["feature"].shape == (12, 94)

    def test_class_counts_property(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        manifest = _make_audio_manifest(n_samples=20)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))
        ds = AudioDataset(manifest=manifest, feature_type="mfcc", features_root=tmp_path)
        counts = ds.class_counts
        assert sum(counts.values()) == len(ds)

    def test_default_augment_does_not_change_shape(self, tmp_path):
        from shield_models.data.audio_dataset import AudioDataset
        feature = np.random.rand(39, 94).astype(np.float32)
        augmented = AudioDataset._default_augment(feature)
        assert augmented.shape == feature.shape


# ─── TextDataset tests ────────────────────────────────────────────────────────


class TestTextDataset:
    """Tests for TextDataset class."""

    @pytest.fixture(autouse=True)
    def setup(self):
        try:
            import torch
            self._torch = torch
        except ImportError:
            pytest.skip("torch not installed")

    def _make_mock_tokenized_data(self, n: int = 10) -> list:
        """Create mock pre-tokenized records."""
        return [
            {
                "input_ids": list(range(128)),
                "attention_mask": [1] * 64 + [0] * 64,
                "label": i % 2,
            }
            for i in range(n)
        ]

    def test_pretokenized_mode_len(self):
        from shield_models.data.text_dataset import TextDataset
        data = self._make_mock_tokenized_data(10)
        ds = TextDataset(tokenized_data=data)
        assert len(ds) == 10

    def test_pretokenized_mode_returns_tensors(self):
        from shield_models.data.text_dataset import TextDataset
        data = self._make_mock_tokenized_data(5)
        ds = TextDataset(tokenized_data=data)
        sample = ds[0]
        assert isinstance(sample["input_ids"], self._torch.Tensor)
        assert isinstance(sample["attention_mask"], self._torch.Tensor)
        assert isinstance(sample["label"], self._torch.Tensor)

    def test_pretokenized_mode_label_dtype(self):
        from shield_models.data.text_dataset import TextDataset
        data = self._make_mock_tokenized_data(5)
        ds = TextDataset(tokenized_data=data)
        assert ds[0]["label"].dtype == self._torch.long

    def test_from_manifest_creates_dataset(self):
        from shield_models.data.text_dataset import TextDataset

        class MockTokenizer:
            def encode(self, text):
                return {
                    "input_ids": [1] * 16,
                    "attention_mask": [1] * 16,
                }

        manifest = _make_text_manifest(n_samples=10)
        ds = TextDataset.from_manifest(
            manifest=manifest,
            tokenizer=MockTokenizer(),
        )
        assert len(ds) == 10

    def test_from_manifest_split_filtering(self):
        from shield_models.data.text_dataset import TextDataset

        class MockTokenizer:
            def encode(self, text):
                return {"input_ids": [1] * 16, "attention_mask": [1] * 16}

        manifest = _make_text_manifest(n_samples=20)
        n_train = sum(1 for r in manifest if r.get("split") == "train")
        ds = TextDataset.from_manifest(
            manifest=manifest,
            tokenizer=MockTokenizer(),
            split="train",
        )
        assert len(ds) == n_train

    def test_mismatch_texts_labels_raises(self):
        from shield_models.data.text_dataset import TextDataset
        with pytest.raises(ValueError, match="same length"):
            TextDataset(texts=["a", "b", "c"], labels=[0, 1])

    def test_no_input_raises(self):
        from shield_models.data.text_dataset import TextDataset
        with pytest.raises(ValueError):
            TextDataset()

    def test_from_cache_json(self, tmp_path):
        from shield_models.data.text_dataset import TextDataset
        data = self._make_mock_tokenized_data(8)
        cache_path = tmp_path / "cache.json"
        with open(cache_path, "w") as f:
            json.dump(data, f)
        ds = TextDataset.from_cache(cache_path=cache_path)
        assert len(ds) == 8

    def test_from_cache_missing_raises(self, tmp_path):
        from shield_models.data.text_dataset import TextDataset
        with pytest.raises(FileNotFoundError):
            TextDataset.from_cache(tmp_path / "nonexistent.json")

    def test_class_counts_binary(self):
        from shield_models.data.text_dataset import TextDataset
        data = [
            {"input_ids": [1], "attention_mask": [1], "label": 0},
            {"input_ids": [1], "attention_mask": [1], "label": 1},
            {"input_ids": [1], "attention_mask": [1], "label": 1},
        ]
        ds = TextDataset(tokenized_data=data)
        counts = ds.class_counts
        assert counts[0] == 1
        assert counts[1] == 2


# ─── ShieldDataLoader tests ───────────────────────────────────────────────────


class TestShieldDataLoader:
    """Tests for ShieldDataLoader factory methods."""

    @pytest.fixture(autouse=True)
    def setup(self):
        try:
            import torch
            self._torch = torch
        except ImportError:
            pytest.skip("torch not installed")

    def test_get_audio_loader_returns_dataloader(self, tmp_path):
        from shield_models.data.dataloader import ShieldDataLoader
        manifest = _make_audio_manifest(n_samples=20)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))

        loader = ShieldDataLoader.get_audio_loader(
            manifest=manifest,
            feature_type="mfcc",
            features_root=tmp_path,
            batch_size=4,
            shuffle=False,
        )
        assert len(loader.dataset) == 20

    def test_audio_loader_batch_shape(self, tmp_path):
        from shield_models.data.dataloader import ShieldDataLoader
        manifest = _make_audio_manifest(n_samples=8)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))

        loader = ShieldDataLoader.get_audio_loader(
            manifest=manifest,
            feature_type="mfcc",
            features_root=tmp_path,
            batch_size=4,
            shuffle=False,
        )
        batch = next(iter(loader))
        assert batch["feature"].shape == (4, 39, 94)
        assert batch["label"].shape == (4,)

    def test_audio_loader_split_filter(self, tmp_path):
        from shield_models.data.dataloader import ShieldDataLoader
        manifest = _make_audio_manifest(n_samples=20)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))

        n_train = sum(1 for r in manifest if r["split"] == "train")
        loader = ShieldDataLoader.get_audio_loader(
            manifest=manifest,
            feature_type="mfcc",
            features_root=tmp_path,
            split="train",
            batch_size=4,
            shuffle=False,
        )
        assert len(loader.dataset) == n_train

    def test_loader_info(self, tmp_path):
        from shield_models.data.dataloader import ShieldDataLoader
        manifest = _make_audio_manifest(n_samples=10)
        _save_mock_features(manifest, tmp_path, "mfcc", (39, 94))

        loader = ShieldDataLoader.get_audio_loader(
            manifest=manifest,
            feature_type="mfcc",
            features_root=tmp_path,
            batch_size=4,
        )
        info = ShieldDataLoader.loader_info(loader)
        assert info["n_samples"] == 10
        assert info["batch_size"] == 4

    def test_get_text_loader_from_cache(self, tmp_path):
        from shield_models.data.dataloader import ShieldDataLoader
        import json

        data = [
            {"input_ids": [1] * 16, "attention_mask": [1] * 16, "label": i % 2}
            for i in range(12)
        ]
        cache_path = tmp_path / "tokenized.json"
        with open(cache_path, "w") as f:
            json.dump(data, f)

        loader = ShieldDataLoader.get_text_loader_from_cache(
            cache_path=cache_path,
            batch_size=4,
        )
        assert len(loader.dataset) == 12
        batch = next(iter(loader))
        assert "input_ids" in batch
        assert "label" in batch
