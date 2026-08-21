# Datasets

This document describes the datasets used throughout the S.H.I.E.L.D. project.

The project combines multiple machine learning tasks. Each task may use one or more datasets during training and evaluation.

This document serves as the source of truth for dataset organization, preprocessing, and usage.

---

# Dataset Principles

Datasets should be:

- Publicly available whenever possible.
- Properly licensed.
- Versioned.
- Reproducible.
- Documented.
- Kept independent from model code.

Large datasets should **not** be committed to Git.

---

# Tasks

The project currently contains three ML tasks.

| Task | Purpose |
|-------|----------|
| Speech Emotion Recognition | Detect speaker emotion |
| Speech-to-Text | Convert speech into text |
| Toxicity Classification | Detect abusive language |

---

# Speech Emotion Recognition

## Unified Emotion Taxonomy (7 Classes)

All SER datasets are mapped to the following shared label set:

| Index | Label     |
|-------|-----------|
| 0     | neutral   |
| 1     | happy     |
| 2     | sad       |
| 3     | angry     |
| 4     | fearful   |
| 5     | disgust   |
| 6     | surprised |

---

## Active Datasets

### RAVDESS

Purpose

- Emotion recognition

Native emotions → S.H.I.E.L.D. labels

- Neutral (1) → neutral
- Calm (2) → **neutral** (merged — TESS/IEMOCAP do not distinguish calm)
- Happy (3) → happy
- Sad (4) → sad
- Angry (5) → angry
- Fearful (6) → fearful
- Disgust (7) → disgust
- Surprised (8) → surprised

Source: https://zenodo.org/record/1188976

---

### TESS

Purpose

- Emotion recognition with controlled studio recordings

Native emotions → S.H.I.E.L.D. labels

- angry → angry
- disgust → disgust
- fear → fearful
- happy → happy
- neutral → neutral
- ps (pleasant surprise) → surprised
- sad → sad

Source: University of Toronto

---

### IEMOCAP

Purpose

- Dyadic conversational emotion recognition

Native emotions → S.H.I.E.L.D. labels

- neu → neutral
- hap → happy
- exc (excited) → **happy** (merged)
- sad → sad
- ang → angry
- fru (frustrated) → **angry** (merged)
- fea → fearful
- dis → disgust
- sur → surprised
- oth → neutral (fallback)

Source: USC SAIL Laboratory

---

### Future SER Datasets

- CREMA-D — diverse speakers, natural pronunciation
- MELD — dialogue-based, context-aware emotion recognition

---

# Speech-to-Text

Current Model

- OpenAI Whisper

Whisper is used directly for inference and does not require custom training during the initial project phase.

Future improvements may include:

- Domain adaptation
- Fine tuning
- Multilingual support

---

# Toxicity Classification

## Unified Toxicity Schema (Phase 1 — Binary)

| Index | Label     |
|-------|-----------|
| 0     | non_toxic |
| 1     | toxic     |

## Active Datasets

### Davidson et al. (2017)

Label mapping: hate_speech (0) → toxic, offensive_language (1) → toxic, neither (2) → non_toxic

Source: https://github.com/t-davidson/hate-speech-and-offensive-language

### OLID

Label mapping: OFF → toxic, NOT → non_toxic

Source: https://sites.google.com/site/offensevalsharedtask/

### Waseem & Hovy (2016)

Label mapping: racism → toxic, sexism → toxic, neither → non_toxic

Note: Davidson and Waseem are both Twitter-sourced. Cross-dataset deduplication is applied.

Source: https://github.com/zeeraktalat/hatespeech

## Future Datasets

- Jigsaw Toxic Comment Classification
- Civil Comments
- GoEmotions (auxiliary emotion signals)

---

# Dataset Directory

Implemented structure

```text
datasets/
├── raw/
│   ├── ravdess/
│   ├── tess/
│   ├── iemocap/
│   ├── davidson/
│   ├── olid/
│   └── waseem/
├── processed/
│   ├── audio/
│   └── text/
├── features/
│   ├── mfcc/     # (39, T) arrays
│   ├── mel/      # (128, T) arrays
│   └── chroma/   # (12, T) arrays
└── metadata/     # JSON manifests
```

See `datasets/README.md` for full documentation.

---

# Preprocessing

Typical preprocessing includes

Audio

- Resampling
- Noise Reduction
- Silence Removal
- Normalization

Text

- Unicode normalization
- Whitespace cleanup
- Tokenization

Avoid aggressive preprocessing that removes semantic meaning.

---

# Dataset Versioning

Every dataset should record

- Source
- Version
- Download date
- License
- Preprocessing steps

This improves reproducibility.

---

# Data Splits

Recommended split

- Training
- Validation
- Testing

Avoid data leakage between splits.

---

# Security

Datasets containing personal or sensitive information should never be committed to GitHub.

Use environment-specific storage when necessary.

---

# Future Datasets

Possible additions

- IEMOCAP
- EmoDB
- LibriSpeech
- VoxCeleb

Only introduce new datasets after documenting their purpose.

---

# Related Documents

- project.md
- architecture.md
- inference-pipeline.md