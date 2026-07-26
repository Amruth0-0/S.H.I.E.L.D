---
name: Train SER Model
description: Train and improve Speech Emotion Recognition (SER) models for S.H.I.E.L.D.
---

# Train SER Model

## Goal

Train, evaluate, and export Speech Emotion Recognition models suitable for real-time moderation.

---

## When to Use

Use this skill when:

- Training a new SER model
- Fine-tuning an existing model
- Improving emotion classification
- Experimenting with new architectures

---

## Before You Start

Read:

- `AGENTS.md`
- `SKILLS.md`
- `.superpowers/context/datasets.md`
- `.superpowers/context/inference-pipeline.md`

Adopt:

- Machine Learning Engineer

---

## Workflow

### 1. Prepare Dataset

Verify:

- Labels
- Audio quality
- Sampling rate
- Class balance

---

### 2. Build Dataset Pipeline

Implement

- Loading
- Preprocessing
- Feature extraction
- Data augmentation (if required)

---

### 3. Train Model

Track

- Training loss
- Validation loss
- Accuracy
- F1 Score

Save checkpoints regularly.

---

### 4. Evaluate

Compare against the current production model.

Do not replace a production model without measurable improvements.

---

### 5. Export Model

Export a production-ready checkpoint.

Document

- Version
- Metrics
- Dataset
- Training configuration

---

## Best Practices

- Keep experiments reproducible.
- Save checkpoints.
- Track metrics.
- Version trained models.

---

## Common Mistakes

- Training without validation
- Ignoring class imbalance
- Missing experiment tracking
- Overfitting

---

## Templates

- `templates/ml-training-script.md`

---

## Examples

- `examples/new-ml-model.md`

---

## Expected Output

- Trained model
- Evaluation metrics
- Exported checkpoint
- Updated documentation