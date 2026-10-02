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

| Stage | Target Latency | Notes |
|--------|----------------|-------|
| Audio Capture | < 20 ms | — |
| Streaming | < 50 ms | — |
| SER | < 30 ms (mock) / < 150 ms (real) | Runs on every chunk |
| Whisper (tiny, CPU) | < 500 ms | Runs only when SER triggers |
| Toxicity | < 80 ms (mock) / < 100 ms (real) | Runs only when ASR succeeds |
| Decision Engine | < 20 ms | Pure logic, no IO |
| Dashboard Update | < 50 ms | — |
| **End-to-end (full path)** | **< 1 000 ms** | SER + ASR + Toxicity + Decision |

These targets may evolve as the system matures.

---

# Rolling Audio Context Window

When SER triggers on a 500 ms chunk, forwarding only that chunk to Whisper
provides insufficient context for a coherent transcript.

Instead, the pipeline collects the last N seconds of audio (default: 4 seconds,
configurable via `PIPELINE_ASR_WINDOW_SECONDS`) from the session buffer and
passes this window to ASR.

This ensures the transcript covers the full utterance that triggered the alert,
not just the final 500 ms fragment.

The triggering chunk is always included as the final segment of the window.

---

# Failure Handling

Each stage should fail independently.

Examples:

If SER fails or times out:

- Return neutral emotion, confidence 0.0.
- Do not forward to ASR.
- Decision engine returns allow (no signal to act on).

If Whisper fails or times out:

- Return `ASRResult(success=False, fallback=True)`.
- Decision engine defaults to `flag_for_review`.
- Never silently allow or crash the pipeline.

If Toxicity Model fails or times out:

- Return a safe fallback result (label=safe, confidence=0.0).
- Continue displaying emotion results.
- Decision engine produces a warn or allow outcome.

The pipeline degrades gracefully rather than terminating completely.

---

# Audit Log

Every moderation decision emits a structured audit log entry via Python's
standard logging module.

Fields included in every entry:

- `session_id`
- `action` (allow / warn / mask / mute / flag_for_review)
- `emotion` and `emotion_confidence`
- `toxicity` label and `toxicity_confidence`
- `fusion_score`
- `asr_fallback` flag
- `total_latency_ms`
- `timestamp`

Audit entries are prefixed `[AUDIT]` and written to the structured log output.
They feed the Logging & Audit stage in the system architecture and provide
the raw data for false-positive analysis during Phase 1 evaluation.

---

# Structured Latency Instrumentation (Phase 2)

In addition to the `[AUDIT]` log, every decision now emits a `[LATENCY]` JSON
log line via `pipeline/latency_logger.py`:

```text
[LATENCY] {"session_id": "...", "chunk_index": 42, "ser_latency_ms": 12.4,
           "asr_latency_ms": 480.1, "toxicity_latency_ms": 95.3,
           "total_latency_ms": 587.8, "action": "mute",
           "pipeline_path": "full", "timestamp": 1700000000.0}
```

These records are parsed offline by `evaluation/latency_analysis.py` to compute
p50/p95/p99 distributions and recommend a delay buffer length for the Native
Shell intercept system.

See `context/delay-buffer-intercept.md` for the full Phase 2 intercept design.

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