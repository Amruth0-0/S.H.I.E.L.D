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

## Primary Datasets

### RAVDESS

Purpose

- Emotion recognition

Emotions

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

Advantages

- High quality recordings
- Balanced classes
- Widely used benchmark

---

### CREMA-D

Purpose

Speech emotion recognition using multiple speakers.

Advantages

- Diverse speakers
- Natural pronunciation
- Large vocabulary

---

### MELD

Purpose

Emotion recognition in conversations.

Advantages

- Context-aware
- Multi-speaker
- Dialogue based

Useful for future conversational emotion modeling.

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

Potential datasets

- Jigsaw Toxic Comment Classification
- Hate Speech Detection datasets
- GoEmotions (auxiliary)
- Civil Comments

Purpose

Train transformer models capable of identifying:

- Toxicity
- Hate Speech
- Harassment
- Threats
- Offensive Language

---

# Dataset Directory

Recommended structure

```text
datasets/

raw/
processed/
external/

ravdess/
crema-d/
meld/

scripts/
metadata/
```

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