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

Large datasets should **not** be committed to Git. `datasets/raw/` and
`datasets/metadata/jigsaw_manifest.json` are in `.gitignore`; `datasets/README.md`
explains how to get each untracked file back.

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
- Calm (2) → **neutral** (merged — TESS does not distinguish calm)
- Happy (3) → happy
- Sad (4) → sad
- Angry (5) → angry
- Fearful (6) → fearful
- Disgust (7) → disgust
- Surprised (8) → surprised

Source: https://zenodo.org/record/1188976

Licence: CC BY-NC-SA 4.0 (non-commercial).

Use in SER v2: speaker-independent split. Test = 5 actors (300 clips), validation = 2 actors.
RAVDESS test accuracy is the headline SER figure because its test speakers are unseen.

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

Use in SER v2: only 2 female speakers, and the same speakers appear in train, validation and
test. TESS accuracy (100 %) therefore does not measure generalisation and inflates any combined
RAVDESS+TESS figure.

---

### Known Limitations of the SER Data

- Both corpora are acted speech; spontaneous call audio is expected to be harder.
- Speakers are North American (RAVDESS) or female (TESS); other accents and ages are not covered.
- Noisy / cheap-microphone test conditions are simulated, not real recordings.
- Models are trained on whole utterances; the live pipeline scores 0.5 s chunks.

Details and numbers: `shield_models/ser/docs/bias_caveats.md` and `shield_models/exported/model_card.md`.

---

### Future SER Datasets

- IEMOCAP — Dyadic conversational emotion recognition (USC SAIL Laboratory)
- CREMA-D — Diverse speakers, natural pronunciation
- MELD — Dialogue-based, context-aware emotion recognition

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

### Jigsaw Toxic Comment Classification Challenge

Label mapping: ANY of (toxic, severe_toxic, obscene, threat, insult, identity_hate) = 1 → toxic, all zero → non_toxic

Source: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data

Licence: obtained under the Kaggle competition rules; the comment text comes from Wikipedia
(CC BY-SA). The repository does not redistribute the text, so the full-text manifest
(`datasets/metadata/jigsaw_manifest.json`, ~80 MB) is not tracked.

Known limitations

- Written Wikipedia talk-page comments, not speech transcripts.
- English only.
- Jigsaw-trained classifiers are known to over-score non-toxic text that mentions identity terms;
  the released model has not been audited for this.

Released model: DistilBERT fine-tuned on Jigsaw (binary). Test split: 23,814 comments.
Metrics: `shield_models/exported/toxicity_evaluation.json`.

## Future Datasets

- Davidson et al. (2017) — hate_speech/offensive_language → toxic, neither → non_toxic
- OLID — OFF → toxic, NOT → non_toxic
- Waseem & Hovy (2016) — racism/sexism → toxic, neither → non_toxic

The `davidson`, `olid` and `waseem` manifests in `datasets/metadata/` are synthetic mock data, not
the real corpora.
- Civil Comments
- GoEmotions (auxiliary emotion signals)

---

# Dataset Directory

Implemented structure

```text
datasets/
├── raw/          # git-ignored; download locally
│   ├── ravdess/
│   ├── tess/
│   ├── jigsaw/
│   ├── davidson/  # mock CSV only
│   ├── olid/      # mock CSV only
│   └── waseem/    # mock CSV only
├── processed/
│   ├── audio/
│   └── text/
├── features/
│   ├── mfcc/     # (39, T) arrays
│   ├── mel/      # (128, T) arrays
│   └── chroma/   # (12, T) arrays
└── metadata/     # JSON manifests (jigsaw_manifest.json is git-ignored)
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