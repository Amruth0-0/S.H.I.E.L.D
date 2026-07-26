---
name: Decision Engine
description: Implement or extend the moderation decision engine for S.H.I.E.L.D.
---

# Decision Engine

## Goal

Combine emotion, transcription, and toxicity predictions into a single moderation decision.

---

## When to Use

Use this skill when:

- Adding moderation rules
- Adjusting thresholds
- Introducing new moderation actions
- Improving decision quality

---

## Before You Start

Read:

- `AGENTS.md`
- `.superpowers/context/inference-pipeline.md`
- `.superpowers/context/architecture.md`

Adopt:

- Backend Engineer

Collaborate with:

- Machine Learning Engineer

---

## Workflow

### 1. Understand Inputs

Possible inputs include:

- Emotion
- Emotion confidence
- Toxicity
- Toxicity confidence
- Transcript
- Session metadata

---

### 2. Define Rules

Rules should be:

- Deterministic
- Explainable
- Easy to modify

---

### 3. Produce Actions

Possible outputs:

- Allow
- Warn
- Mask
- Mute
- Flag

---

### 4. Handle Edge Cases

Consider:

- Missing predictions
- Low confidence
- Empty transcript
- Conflicting results

---

### 5. Test

Verify:

- Every rule
- Priority handling
- False positives
- False negatives

---

## Best Practices

- Keep rules configurable.
- Avoid hardcoded values.
- Document every new rule.
- Make decisions explainable.

---

## Common Mistakes

- Mixing ML inference with decision logic
- Nested conditionals
- Undocumented rules
- Hidden thresholds

---

## Templates

- `templates/decision-engine-rule.md`

---

## Examples

- `examples/feature-end-to-end.md`

---

## Expected Output

- New moderation rule
- Tests
- Documentation updates