---
name: Evaluate Model
description: Evaluate machine learning models before deployment.
---

# Evaluate Model

## Goal

Measure model quality using consistent evaluation metrics before integrating into the moderation pipeline.

---

## When to Use

Use this skill when:

- Comparing models
- Validating new checkpoints
- Measuring improvements
- Preparing production releases

---

## Before You Start

Read:

- `AGENTS.md`
- `.superpowers/context/datasets.md`

Adopt:

- Machine Learning Engineer

---

## Workflow

### 1. Load Evaluation Dataset

Use the approved validation or test dataset.

---

### 2. Generate Predictions

Run inference without modifying model weights.

---

### 3. Compute Metrics

Evaluate

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

### 4. Compare Results

Benchmark against the current production model.

---

### 5. Document Results

Record

- Metrics
- Model version
- Dataset version
- Observations

---

## Best Practices

- Evaluate on unseen data.
- Keep evaluation reproducible.
- Record every experiment.

---

## Common Mistakes

- Evaluating on training data
- Reporting only accuracy
- Ignoring false positives
- Missing documentation

---

## Templates

- `templates/ml-training-script.md`

---

## Examples

- `examples/new-ml-model.md`

---

## Expected Output

- Evaluation report
- Benchmark comparison
- Deployment recommendation