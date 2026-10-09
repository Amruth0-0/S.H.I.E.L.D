# S.H.I.E.L.D. — Machine Learning Module

The `shield_models/` package provides the complete data preprocessing, feature extraction, and data loading pipeline for the S.H.I.E.L.D. voice moderation platform.

---

## Package Structure

```text
shield_models/
├── preprocessing/
│   ├── audio_preprocessing.py  # Audio standardization & augmentation
│   ├── feature_extractor.py    # MFCC, Mel, Chroma extraction & caching
│   ├── text_preprocessing.py   # Text cleaning, label mapping, deduplication
│   ├── tokenization.py         # HuggingFace tokenizer wrapper & caching
│   └── dataset_manager.py      # Dataset orchestration & manifest generation
│
├── data/
│   ├── audio_dataset.py        # PyTorch AudioDataset (lazy .npy loading)
│   ├── text_dataset.py         # PyTorch TextDataset (pre-tok & on-the-fly)
│   └── dataloader.py           # ShieldDataLoader unified factory
│
├── tests/
│   ├── test_audio_pipeline.py
│   ├── test_text_pipeline.py
│   └── test_dataloaders.py
│
└── notebooks/
    └── eda.ipynb               # Exploratory Data Analysis
```

---

## Quick Start

### Install Dependencies

```bash
pip install -r backend/requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`backend/requirements.txt` holds the pinned runtime set (inference only);
`requirements-dev.txt` adds tests, training and notebook extras.

### Cache Models for Offline Use

```bash
scripts/fetch_models.sh   # git lfs pull + Whisper weights + DistilBERT tokenizer → models_cache/
```

`shield_models/model_cache.py` resolves the cached tokenizer/Whisper checkpoint
(`SHIELD_MODELS_CACHE_DIR`, default `<repo>/models_cache`) and falls back to
the Hugging Face Hub / Whisper download when they are absent.

### Generate Mock Data (Offline Testing)

```bash
python -m shield_models.preprocessing.dataset_manager --generate-mock --process-all
```

### Run Tests

```bash
python -m pytest shield_models/tests/ -v
```

### Run EDA Notebook

```bash
jupyter lab shield_models/notebooks/eda.ipynb
```

---

## Module Reference

### `AudioPreprocessor`

```python
from shield_models.preprocessing.audio_preprocessing import AudioPreprocessor

pp = AudioPreprocessor(sample_rate=16_000, duration=3.0)
audio = pp.load("path/to/file.wav")          # Load + resample to 16 kHz mono
audio = pp.preprocess(audio)                  # Trim → normalize → pad/truncate
audio = pp.augment(audio, techniques=["noise", "pitch_shift"])
```

### `FeatureExtractor`

```python
from shield_models.preprocessing.feature_extractor import FeatureExtractor

fx = FeatureExtractor(features_root="datasets/features")
mfcc   = fx.extract_mfcc(audio)    # shape (39, T)
mel    = fx.extract_mel(audio)     # shape (128, T)
chroma = fx.extract_chroma(audio)  # shape (12, T)
fx.save_feature(mfcc, "mfcc", "sample_001")
```

### `TextPreprocessor`

```python
from shield_models.preprocessing.text_preprocessing import TextPreprocessor

pp = TextPreprocessor()
cleaned = pp.clean("Check @user this http://link.com 😊")
# → "check this emoji"

# Jigsaw row: any of the 6 toxicity columns being 1 → toxic
row = {"toxic": 1, "severe_toxic": 0, "obscene": 0,
       "threat": 0, "insult": 0, "identity_hate": 0}
label = pp.map_jigsaw_label(row)    # → 1 (toxic)

texts, labels = pp.deduplicate(texts, labels)
weights = pp.compute_class_weights(labels)  # {0: 0.6, 1: 2.5}
```

### `ShieldTokenizer`

```python
from shield_models.preprocessing.tokenization import ShieldTokenizer

tokenizer = ShieldTokenizer(model_name="distilbert-base-uncased", max_length=128)
encoded = tokenizer.encode("This is toxic content")
tokenized = tokenizer.tokenize_dataset(texts, labels)
tokenizer.save_cache(tokenized, "datasets/processed/text/tokenized.pt")
```

### `DatasetManager`

```python
from shield_models.preprocessing.dataset_manager import DatasetManager

manager = DatasetManager(root=".", seed=42)
manager.initialize_directories()
manifest = manager.generate_mock_audio_data(n_samples_per_emotion=10)
manifest = manager.speaker_separated_split(manifest)
manager.save_manifest(manifest, "audio_manifest")
```

### `ShieldDataLoader`

```python
from shield_models.data.dataloader import ShieldDataLoader

# Audio
train_loader = ShieldDataLoader.get_audio_loader(
    manifest=manifest,
    feature_type="mfcc",       # "mfcc" | "mel" | "chroma"
    features_root="datasets/features",
    split="train",
    batch_size=32,
    shuffle=True,
    augment=True,
    balance_classes=True,
)

# Text (on-the-fly)
text_loader = ShieldDataLoader.get_text_loader(
    manifest=text_manifest,
    tokenizer=tokenizer,
    split="train",
    batch_size=64,
    shuffle=True,
)

# Text (from cache)
text_loader = ShieldDataLoader.get_text_loader_from_cache(
    cache_path="datasets/processed/text/tokenized.pt",
    batch_size=64,
    shuffle=True,
)

for batch in train_loader:
    features = batch["feature"]   # FloatTensor (B, 39, T)
    labels   = batch["label"]     # LongTensor  (B,)
```

---

## Supported Datasets

### Audio — Speech Emotion Recognition

| Dataset   | Speakers | Classes | Notes |
|-----------|----------|---------|-------|
| RAVDESS   | 24       | 8 → 7   | `calm` merged into `neutral` |
| TESS      | 2        | 7       | Fully aligned |

### Text — Toxicity Detection

| Dataset   | Platform | Labels | Phase 1 |
|-----------|----------|--------|---------|
| Jigsaw    | Wikipedia Comments | 6 binary columns → unified binary | binary |

---

## Label Taxonomies

### Unified Emotion Labels (7 classes)
`neutral` · `happy` · `sad` · `angry` · `fearful` · `disgust` · `surprised`

### Unified Toxicity Labels (Phase 1 binary)
`0 = non_toxic` · `1 = toxic`

For detailed mapping tables, see [`datasets/README.md`](../datasets/README.md).

---

## Architecture Notes

- Features are stored as `.npy` files keyed by `sample_id` to allow independent reloading.
- Manifests are JSON files in `datasets/metadata/` linking raw paths, processed paths, labels, speaker IDs, and split assignments.
- Splits use speaker-level separation to prevent data leakage between train/val/test.
- All preprocessing is deterministic given the same `seed` parameter.
- Augmentation is applied only during training, never at inference.

---

## Related Documents

- [`datasets/README.md`](../datasets/README.md) — Dataset sources and label mappings
- [`.superpowers/context/datasets.md`](../.superpowers/context/datasets.md) — Project dataset context
- [`.superpowers/context/inference-pipeline.md`](../.superpowers/context/inference-pipeline.md) — How features feed into inference
