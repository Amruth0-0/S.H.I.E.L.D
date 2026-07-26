---
name: Feature Extraction
description: Build reusable audio preprocessing and feature extraction pipelines for machine learning models.
---

# Feature Extraction

## Goal

Convert raw audio into standardized features suitable for Speech Emotion Recognition and other ML models.

---

## When to Use

Use this skill when:

- Adding a new dataset
- Training a new model
- Improving preprocessing
- Supporting a new feature representation

---

## Before You Start

Read:

- `AGENTS.md`
- `SKILLS.md`
- `.superpowers/context/datasets.md`

Adopt:

- Machine Learning Engineer

---

## Workflow

1. Validate audio format and sampling rate.
2. Normalize audio.
3. Remove silence when appropriate.
4. Extract required features.
5. Verify feature dimensions.
6. Benchmark preprocessing time.

---

## Supported Features

- MFCC
- Mel Spectrogram
- Chroma
- Raw Waveform (when applicable)

---

## Best Practices

- Keep preprocessing deterministic.
- Reuse feature pipelines.
- Cache expensive computations.

---

## Common Mistakes

- Mixing feature extraction with model inference
- Inconsistent sample rates
- Missing normalization
- Different preprocessing for train and inference

---

## Examples

- `examples/new-ml-model.md`

---

## Expected Output

- Reusable preprocessing pipeline
- Feature extractor
- Documentation updates