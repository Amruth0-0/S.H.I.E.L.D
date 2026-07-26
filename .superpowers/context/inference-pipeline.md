# Inference Pipeline

This document describes the complete runtime execution flow of S.H.I.E.L.D., from the moment a user speaks until a moderation decision is displayed on the dashboard.

Unlike `architecture.md`, which describes the system structure, this document focuses on **how data flows through the system during inference**.

---

# Objectives

The inference pipeline is designed to:

- Process live audio streams.
- Detect emotions from speech.
- Generate accurate transcriptions.
- Detect toxic or abusive language.
- Combine multiple signals into a moderation decision.
- Provide results with minimal latency.
- Support future scalability.

---

# End-to-End Pipeline

```text
User Speech
      │
      ▼
Audio Capture
      │
      ▼
WebSocket Streaming
      │
      ▼
FastAPI Backend
      │
      ▼
Audio Preprocessing
      │
      ▼
Speech Emotion Recognition
      │
      ▼
Speech-to-Text (Whisper)
      │
      ▼
Text Preprocessing
      │
      ▼
Toxicity Classification
      │
      ▼
Decision Engine
      │
      ▼
Moderation Result
      │
      ▼
Dashboard Update
```

---

# Step 1 — Audio Capture

The user speaks through a microphone.

The frontend captures audio in small chunks suitable for streaming.

Responsibilities:

- Record microphone input.
- Buffer audio.
- Encode audio.
- Stream continuously.

Output:

```
Audio Chunks
```

---

# Step 2 — Audio Streaming

Audio chunks are transmitted to the backend using WebSockets.

Reasons for using WebSockets:

- Low latency
- Continuous streaming
- Bidirectional communication
- Reduced overhead

The backend should acknowledge incoming chunks when required.

Output:

```
Streaming Audio
```

---

# Step 3 — Audio Preprocessing

The backend prepares incoming audio before inference.

Possible operations include:

- Resampling
- Noise reduction
- Silence removal
- Normalization
- Voice Activity Detection (VAD)
- Audio segmentation

The preprocessing pipeline should remain independent of individual models.

Output:

```
Clean Audio
```

---

# Step 4 — Speech Emotion Recognition (SER)

The processed audio is passed to the SER model.

Responsibilities:

- Extract acoustic features.
- Predict speaker emotion.
- Return confidence scores.

Example output:

```json
{
    "emotion": "Angry",
    "confidence": 0.94
}
```

The backend should treat the model as a black box.

---

# Step 5 — Speech-to-Text

The same audio segment is passed to Whisper.

Responsibilities:

- Convert speech into text.
- Preserve punctuation where possible.
- Support multilingual inference in future versions.

Example output:

```text
I am really frustrated with this situation.
```

---

# Step 6 — Text Preprocessing

Before toxicity detection, the transcription may undergo preprocessing.

Typical operations:

- Remove unnecessary whitespace.
- Normalize punctuation.
- Handle Unicode.
- Preserve contextual meaning.

Avoid aggressive cleaning that changes sentence intent.

---

# Step 7 — Toxicity Classification

The cleaned transcription is evaluated using a transformer-based NLP model.

Possible predictions:

- Safe
- Offensive
- Toxic
- Hate Speech
- Threat
- Harassment

Example output:

```json
{
    "label": "Toxic",
    "confidence": 0.91
}
```

---

# Step 8 — Decision Engine

The Decision Engine combines outputs from multiple models.

Inputs include:

- Emotion prediction
- Emotion confidence
- Toxicity prediction
- Toxicity confidence
- Session metadata
- Historical context (future)

The Decision Engine determines the final moderation action.

Example:

```text
Emotion : Angry
Toxicity : High
Confidence : 0.95

↓

Warn Moderator
```

The decision logic should remain configurable and independent of individual models.

---

# Step 9 — Moderation Event

The backend creates a structured moderation event.

Example:

```json
{
    "session_id": "abc123",
    "emotion": "Angry",
    "toxicity": "High",
    "severity": "Critical",
    "action": "Notify Moderator"
}
```

This event is sent to the frontend.

---

# Step 10 — Dashboard Update

The frontend updates the moderation dashboard in real time.

Possible updates include:

- Alert cards
- Session timeline
- Emotion charts
- Toxicity indicators
- Live notifications

The frontend should never perform moderation logic.

---

# Latency Goals

The pipeline should prioritize low latency.

Target:

| Stage | Target Latency |
|--------|----------------|
| Audio Capture | < 20 ms |
| Streaming | < 50 ms |
| SER | < 150 ms |
| Whisper | < 300 ms |
| Toxicity | < 100 ms |
| Decision Engine | < 20 ms |
| Dashboard Update | < 50 ms |

These targets may evolve as the system matures.

---

# Failure Handling

Each stage should fail independently.

Examples:

If SER fails:

- Continue transcription.
- Return unknown emotion.

If Whisper fails:

- Skip toxicity analysis.
- Notify backend.

If Toxicity Model fails:

- Continue displaying emotion results.

The pipeline should degrade gracefully rather than terminating completely.

---

# Future Improvements

Potential enhancements include:

- Streaming Whisper inference
- Speaker diarization
- Multi-speaker conversations
- Context-aware toxicity detection
- Model ensembles
- GPU inference optimization
- Distributed inference services
- Real-time translation
- Adaptive moderation thresholds

---

# Design Guidelines

When extending the pipeline:

- Keep stages independent.
- Avoid sharing internal model logic.
- Preserve consistent data contracts.
- Minimize end-to-end latency.
- Prefer asynchronous processing.
- Document all new stages.

---

# Related Documents

- project.md
- architecture.md
- datasets.md
- deployment.md
- coding-standards.md