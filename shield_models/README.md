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
│   ├── dataset_manager.py      # Dataset orchestration & manifest generation
│   ├── ser_datasets.py         # RAVDESS + TESS download, split manifest, 16 kHz loading
│   └── ser_augment.py          # SER noise / cheap-mic degradations
│
├── ser/                        # SER v2 (wav2vec2 layer 3 + MLP) recipe
│   ├── model.py                # Architecture rebuilt from the shipped ONNX graph
│   ├── export.py               # ONNX fp32 + int8 export, meta, check vs shipped file
│   ├── evaluation.py           # ORT runner, NLL/ECE/F1, threshold rule, tuning guards
│   ├── calibrate_thresholds.py # Temperature + trigger threshold on validation → thresholds.json
│   ├── eval_windows.py         # Accuracy on 0.5 s / 1 s / full-clip windows
│   └── docs/                   # Decisions log, original evaluation + latency
│
├── training/
│   └── train_ser.py            # End-to-end SER v2 training (features → head → export → calibrate)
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

## SER v2 — Reproducible Recipe

The deployed SER model (`exported/ser_w2v_full_int8.onnx`) was trained in an external notebook that is
not in the repository. This recipe rebuilds it from the shipped graph:

- **Architecture** (`ser/model.py`): waveform z-normalisation (eps 1e-7) → public `facebook/wav2vec2-base`,
  first 3 transformer layers, frozen → mean + unbiased std over frames (1536-d) → `(f - mu) / sd` →
  MLP 1536→512→256→7 with BatchNorm, ReLU and dropout. Initializer names match the shipped graph.
- **Verified**: the public wav2vec2-base weights plus the head, `mu` and `sd` read from the shipped
  `ser_w2v_full.onnx` reproduce its logits to ≤ 1.2e-5 (`ser/export.py::verify_against`; test
  `test_rebuilt_model_matches_shipped_onnx`). The backbone was therefore never fine-tuned.
- **Not recoverable**: the original head hyperparameters, augmentation parameters and RAVDESS/TESS
  split lists were not recorded. `train_ser.py` defaults (AdamW lr 1e-3, wd 1e-4, batch 64, dropout 0.3,
  ≤ 100 epochs, patience 15, 2 augmented copies per clip, seed 42) are this recipe's own choices.
- **Int8**: `onnxruntime.quantization.quantize_dynamic`, MatMul/Gemm weights only (QInt8), convolutions
  left in fp32 — the same op mix as the shipped int8 file.

### Steps

```bash
# 1. Data (network, only when needed; datasets/raw is git-ignored)
python -m shield_models.preprocessing.ser_datasets fetch --corpus ravdess --out datasets/raw   # 208 MB, md5-checked
python -m shield_models.preprocessing.ser_datasets fetch --corpus tess --out datasets/raw      # 2,800 WAVs, 281 MB

# 2. Split manifest (RAVDESS actor-disjoint, TESS word-disjoint)
python -m shield_models.preprocessing.ser_datasets manifest \
    --ravdess datasets/raw/ravdess --tess datasets/raw/tess --out datasets/metadata/ser_manifest.csv

# 3. Train → export (fp32 + int8) → calibrate on val → one test report (writes runs/ser/<run>/, not exported/)
python -m shield_models.training.train_ser --manifest datasets/metadata/ser_manifest.csv \
    --data-root datasets/raw --out-dir runs/ser/v2

# 3b. Binary aggression gate (D24): RAVDESS + TESS + CREMA-D (30 train actors), 2-output head;
#     the threshold/window are then chosen with live_trigger on the validation split
python -m shield_models.preprocessing.ser_datasets cremad-split --out datasets/metadata/ser_cremad_split.csv
python -m shield_models.training.train_ser --binary --crop-copies 4 \
    --manifest datasets/metadata/ser_manifest.csv datasets/metadata/ser_cremad_split.csv \
    --data-root datasets/raw --out-dir runs/ser/binary --features-dir runs/ser/features
python -m shield_models.ser.live_trigger \
    --manifest datasets/metadata/ser_cremad_split.csv datasets/metadata/ser_manifest.csv \
    --model runs/ser/binary/ser_w2v_full_int8.onnx --windows 1.0 1.5 \
    --thresholds 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 \
    --out runs/ser/lt_binary.json

# 4. Re-calibrate any SER ONNX on the validation split only
python -m shield_models.ser.calibrate_thresholds --manifest datasets/metadata/ser_manifest.csv \
    --model shield_models/exported/ser_w2v_full_int8.onnx --out runs/ser/thresholds.json

# 5. Accuracy on live-sized windows (validation split, inference only)
python -m shield_models.ser.eval_windows --manifest datasets/metadata/ser_manifest.csv \
    --windows 0.5 1.0 full --max-clips 300 --out runs/ser/windows_val.json
```

Folder layout expected by the manifest builder:

```text
datasets/raw/ravdess/Actor_01/03-01-05-01-02-01-01.wav   # modality-channel-emotion-intensity-statement-rep-actor
datasets/raw/tess/OAF_back_angry.wav                     # speaker_word_emotion (any sub-folders)
```

### Splits

| Corpus | Rule | Val | Test |
|--------|------|-----|------|
| RAVDESS | by actor (speaker-disjoint) | `RAVDESS_VAL_ACTORS` | `RAVDESS_TEST_ACTORS` |
| TESS | by target word (2 speakers only) | 13 % of words | 13 % of words |

### Calibration (`ser/calibrate_thresholds.py`)

Validation split only; the `test` split and `datasets/raw/live_eval*` (CREMA-D + MuTox + team recordings)
are refused. Per condition (`clean`, `degraded` = mic + 10 dB noise) a temperature is fitted by NLL. The live
path runs at the `degraded` temperature, held at T = 1.0 by default (`--degraded-temperature fit` to use the
fitted value). The trigger threshold is the highest value in 0.05…0.95 whose F1 for
`max P(angry, disgust, fearful) ≥ t` vs. "label is angry/disgust/fearful" is within 0.005 of the best.
Output: `thresholds.json` (`anger_threshold`, `ser_temperature`, full `ser_calibration` block; other keys
such as `fusion_theta` are preserved). `--update-meta` writes the same values into a `ser_w2v_meta.json`,
which is what `SERInference` reads.

### Results on the shipped model (2026-10-10, validation split, CPU, inference only)

Split used: RAVDESS val actors 05 + 14 (120 clips), TESS val words (364 clips); `ser_w2v_full_int8.onnx`.

**Calibration** (`calibrate_thresholds.py`, 484 clips × clean/degraded):

| | Value |
|---|---|
| Fitted T, clean | 0.743 (NLL 0.414 → 0.375, ECE 0.102 → 0.063) |
| Fitted T, degraded | 0.727 (not used; live T stays 1.0 by default) |
| Recommended threshold at T = 1.0 | 0.50: precision 0.965, recall 0.951, F1 0.958 (0.40 gives F1 0.950, inside the 0.005 tolerance) |
| Accuracy at T = 1.0 | clean 87.4 %, degraded 82.4 % |

The shipped `ser_w2v_meta.json` (threshold 0.40) is **not** changed by this branch.

**Short windows** (`eval_windows.py`, T = 1.0, threshold 0.40, hop = window / 2, 25 dB energy gate):

| Window | RAVDESS clean acc / false triggers | RAVDESS mic+noise acc / false triggers | TESS clean acc / false triggers (119 clips) |
|---|---|---|---|
| Full clip | 92.5 % / 2.8 % | 74.2 % / 12.5 % | 85.7 % / 1.5 % |
| 1.0 s | 46.0 % / 31.2 % | 37.9 % / 26.6 % | 66.4 % / 9.5 % |
| 0.5 s | 35.5 % / 37.9 % | 25.8 % / 35.8 % | 40.9 % / 23.0 % |

Caveats:

- The shipped model's training actors are unknown. On clean full clips it scores 73–98 % on 23 of 24
  RAVDESS actors (actor 13: 42 %), so seen and unseen actors cannot be told apart and no 2 + 5 actor
  combination reproduces the recorded val/test counts. Actors 05 / 14 may be training speakers; the
  full-clip → window **drop** is the reliable quantity.
- TESS "pleasant surprise" is predicted as *happy* for 88 % of TESS `ps` clips, including clips from the
  training split; every TESS validation error is `surprised → happy`. The recorded 100 % TESS test accuracy is
  consistent with the original run having labelled TESS `ps` as happy (inference — the training code is lost).
  This recipe maps `ps` → surprised as `ser_w2v_meta.json` and `datasets.md` specify.

---

## Toxicity Phase 2 Rebuild (`phase2`, optional)

A multi-source written-text rebuild of the toxicity classifier, with a model comparison,
calibration and reports. It is selectable with `PIPELINE_TOXICITY_MODEL=phase2` but is not
the default; see `exported/model_card.md` (Model 4) and `.superpowers/context/decisions.md` D20.

```bash
bash shield_models/toxicity/run_rebuild.sh                      # every stage (downloads corpora: ask first)
STAGES="export evaluate bias" bash shield_models/toxicity/run_rebuild.sh
python -m shield_models.reports.build_report                     # rebuild toxicity_phase2_report.md
```

Outputs go to `exported/phase2/` and `runs/` only, so the shipped `spoken` and `jigsaw` models are never overwritten.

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
