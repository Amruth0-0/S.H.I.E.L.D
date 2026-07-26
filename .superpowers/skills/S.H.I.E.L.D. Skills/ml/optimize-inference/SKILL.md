---
name: Optimize Inference
description: Improve inference speed and resource utilization while preserving prediction quality.
---

# Optimize Inference

## Goal

Reduce inference latency while maintaining acceptable prediction accuracy.

---

## When to Use

Use this skill when:

- Deploying models
- Improving response time
- Reducing resource usage
- Scaling the moderation pipeline

---

## Before You Start

Read:

- `AGENTS.md`
- `.superpowers/context/inference-pipeline.md`
- `.superpowers/context/deployment.md`

Adopt:

- Machine Learning Engineer

---

## Workflow

### 1. Profile Inference

Measure

- Latency
- CPU usage
- GPU usage
- Memory usage

---

### 2. Identify Bottlenecks

Examples

- Feature extraction
- Model loading
- Large tensors
- Slow preprocessing

---

### 3. Optimize

Consider

- Quantization
- Batching
- Model compilation
- Caching
- Mixed precision

---

### 4. Validate

Ensure prediction quality remains acceptable.

---

### 5. Benchmark

Compare

- Latency
- Throughput
- Resource usage

against the previous implementation.

---

## Best Practices

- Load models once.
- Profile before optimizing.
- Optimize only verified bottlenecks.
- Measure every improvement.

---

## Common Mistakes

- Optimizing prematurely
- Reloading models
- Ignoring memory usage
- Sacrificing accuracy without measurement

---

## Templates

- `templates/ml-inference-model.md`

---

## Examples

- `examples/new-ml-model.md`

---

## Expected Output

- Faster inference pipeline
- Benchmark results
- Updated documentation