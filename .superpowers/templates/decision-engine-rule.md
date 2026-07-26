# Decision Engine Rule Template

## Rule Name

Provide a descriptive name for the moderation rule.

Example:

```text
High Confidence Toxic Speech
```

---

## Objective

Describe the purpose of this rule.

Example:

Escalate conversations where highly toxic language is detected with high confidence.

---

## Trigger Conditions

Define the conditions required for this rule to execute.

Example

```text
Emotion Confidence >= 0.80

AND

Toxicity Confidence >= 0.90

AND

Toxicity Label == "Toxic"
```

---

## Inputs

This rule may use:

- Emotion Prediction
- Emotion Confidence
- Whisper Transcription
- Toxicity Label
- Toxicity Confidence
- Session Metadata
- Conversation Context
- Previous Moderation Events

---

## Decision Logic

Describe the moderation logic.

Example

```text
IF toxicity confidence is high
AND emotion is angry

THEN

Generate Critical Alert
Notify Moderator
```

---

## Output

Define the expected moderation action.

Examples

- Allow
- Warning
- Soft Flag
- Hard Flag
- Notify Moderator
- Escalate
- Temporary Mute

---

## Priority

Specify rule priority.

Example

```text
Critical

High

Medium

Low
```

---

## Edge Cases

Consider:

- Low confidence predictions
- Missing transcription
- Missing emotion prediction
- Empty audio
- Conflicting model outputs

---

## Performance Considerations

The rule should

- Execute quickly
- Avoid unnecessary computation
- Avoid duplicate evaluations
- Produce deterministic results

---

## Testing

Verify

- Rule activates correctly
- Rule does not generate false positives
- Rule priority works correctly
- Expected moderation action is returned

---

## Documentation

Whenever a new rule is added:

Update

- architecture.md (if architecture changes)
- inference-pipeline.md (if pipeline changes)
- examples/ (if behavior changes)
- decision-engine documentation (if applicable)

---

## Example

```text
Rule

High Confidence Toxic Speech

↓

Emotion

Angry (0.92)

↓

Toxicity

Toxic (0.97)

↓

Action

Critical Alert

↓

Notify Moderator

↓

Display Alert on Dashboard
```