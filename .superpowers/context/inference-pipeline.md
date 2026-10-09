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

Every speech chunk (500 ms, after VAD) is passed to the SER model.  On the
live WebSocket path this happens on a per-session worker task, never on the
receive loop (see "Live Scheduling" below).

SER v2 (`shield_models/inference/ser_inference.py`, metadata in
`shield_models/exported/ser_w2v_meta.json`) is one self-contained ONNX graph —
no Hugging Face download, works offline (only `onnxruntime` + `numpy`):

```text
PCM int16 ─► float waveform (16 kHz, ≥ 1 600 samples = 0.1 s)
          ─► ser_w2v_full_int8.onnx   (fp32 fallback: ser_w2v_full.onnx; Git LFS)
               [wav2vec2-base layers 0–3 ─► mean+std pool (1536-d) ─► z-normalise ─► MLP]
          ─► 7 logits (non-finite → error, pipeline falls back to neutral)
          ─► softmax(logits / T)   T = meta.temperature[PIPELINE_SER_TEMPERATURE]
                                   default "degraded" = 1.0
```

Calibration: `anger_threshold` (0.40) was tuned at T = 1.0
(`meta.anger_threshold_condition = "degraded"`), and the live path cannot
tell clean from degraded audio, so the default `PIPELINE_SER_TEMPERATURE` is
`"degraded"`.  The offline "clean" temperature (T = 0.614) sharpens the
distribution and would raise the trigger rate at the same threshold; only
switch it together with `PIPELINE_SER_AGGRESSION_THRESHOLD`.
`backend/tests/test_ser_calibration.py` guards this.

Labels: neutral, happy, sad, angry, fearful, disgust, surprised.

Trigger (emotion-aware): SER forwards audio to ASR only when

```text
max(P(angry), P(disgust), P(fearful)) ≥ anger_threshold   (meta: 0.40, override: PIPELINE_SER_AGGRESSION_THRESHOLD)
```

A confident "happy" or "surprised" prediction never triggers ASR.  When
triggered, `SERResult.emotion/confidence` report the aggression emotion that
fired; otherwise the top-1 prediction.

Example output:

```json
{
    "emotion": "angry",
    "confidence": 0.81,
    "triggered": true,
    "raw_scores": {"neutral": 0.05, "angry": 0.81, "...": 0.0}
}
```

The backend treats the model as a black box behind `RealSERInference`.

Known limitation: SER v2 was trained on whole utterances but runs on 500 ms
chunks live; accuracy on short chunks has not been measured yet.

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

The cleaned transcription is evaluated using a transformer-based NLP model
(DistilBERT, `toxicity_model_int8.onnx`), which outputs a single P(toxic).
`RealToxicityInference` maps it onto pipeline labels:

| P(toxic) | Label | Confidence |
|----------|-------|------------|
| ≥ `PIPELINE_TOXICITY_THRESHOLD` (0.70) | `toxic` | P |
| ≥ `PIPELINE_OFFENSIVE_THRESHOLD` (0.50) | `offensive` | P |
| otherwise | `safe` | 1 − P |

Labels the decision engine understands (the binary model currently produces
only safe / offensive / toxic):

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

The Decision Engine (`backend/pipeline/decision_engine.py`) combines the SER
and toxicity outputs into one **fusion score**:

```text
fusion = PIPELINE_EMOTION_WEIGHT × emotion_confidence
       + PIPELINE_TOXICITY_WEIGHT × P(toxic)        (P(toxic) = 1 − confidence for safe labels)
```

Rules, highest priority first:

| # | Condition | Action |
|---|-----------|--------|
| 1 | ASR fallback (transcription failed / timed out) | `flag_for_review` |
| 2 | SER did not trigger | `allow` (fast path) |
| 3 | toxic-tier label (`toxic`, `harassment`, `hate_speech`, `threat`, any unrecognised non-safe label) | fusion ≥ mute threshold → `mute`; ≥ mask threshold → `mask`; else `warn` |
| 4 | `offensive` | fusion ≥ mask threshold → `mask`; else `warn` |
| 5 | safe / unknown label (emotion triggered) | `warn` |

A toxic or offensive label therefore never yields `allow`. The tiers cover
everything the binary classifier produces (safe / offensive / toxic) while
multi-class labels from other classifiers fall into the toxic tier
(`hate_speech` / `threat` are reported as "Critical severity" in the reason).

Thresholds (`PipelineConfig`, from Settings / `.env`):

| Setting | Default | Meaning |
|---------|---------|---------|
| `PIPELINE_FUSION_MUTE_THRESHOLD` | 0.70 | toxic-tier label muted at/above |
| `PIPELINE_FUSION_MASK_THRESHOLD` | 0.55 | non-safe label masked at/above (warn below) |
| `PIPELINE_THRESHOLDS_FILE` | unset | calibrated `thresholds.json`; its `fusion_theta` replaces the mute threshold |
| `PIPELINE_TOXICITY_THRESHOLD` / `PIPELINE_OFFENSIVE_THRESHOLD` | 0.70 / 0.50 | P(toxic) label bands (Step 7) |

`PipelineConfig` rejects `mask > mute` or `offensive > toxicity` thresholds.

Text-only moderation (`POST /sessions/{id}/analyze-text`) uses
`DecisionEngine.decide_text`: no audio, so fusion = P(toxic) and a safe label
is `allow`; non-safe labels follow rules 3–4.

The decision logic stays configurable and independent of individual models.

---

# Step 9 — Moderation Event

For every decision on the ASR path (SER triggered), the worker:

1. persists it with `crud.persist_moderation_event` (decision row + audit entry),
2. records it with `latency_logger.record`,
3. sends a `moderation_event` message matching `frontend/src/types/index.ts → ModerationEvent`:

```json
{
  "type": "moderation_event",
  "payload": {
    "id": "42",
    "sessionId": "abc123",
    "timestamp": "2026-10-08T12:00:00+00:00",
    "emotion":  {"emotion": "angry", "confidence": 0.81, "timestamp": "..."},
    "toxicity": {"label": "toxic", "confidence": 0.97, "timestamp": "...", "isToxic": true},
    "transcript": "…",
    "severity": "mute",
    "action": "mute",
    "reason": "Toxic language detected: emotion='angry' (0.81), toxicity='toxic' (0.97), fusion=0.91. Muting.",
    "fusionScore": 0.91,
    "latencyMs": 412.3,
    "chunkId": "abc123_000012",
    "startSec": 2.75,
    "endSec": 3.25
  }
}
```

`id` is the persisted Decision row id (a UUID only if persistence failed), so
live events and `GET /sessions/{id}/events` share ids. Serialisation lives in
`backend/app/moderation_events.py`.

Mappings: `fearful → fear`, `surprised → surprise`; action
`flag_for_review → flag`; severity `allow → safe`, `mask / flag_for_review → flag`.

Fast-path allows (SER not triggered) are only latency-logged — they are
neither persisted nor emitted, to avoid four DB rows and UI events per
second of speech.

The worker also reports its progress as `processing_status` messages, sent
only when the stage changes:

```json
{"type": "processing_status",
 "payload": {"stage": "transcription", "sessionId": "abc123", "chunkIndex": 12, "elapsedMs": 18.4}}
```

Stages: `emotion_detection` → (`transcription` → `toxicity_analysis` →
`decision`, only for SER-triggered chunks past the ASR debounce) → `idle`
when the queue is empty. (`capturing` exists in the frontend type for the
demo mode only.)

### Offline analysis (same path)

`POST /sessions/{id}/analyze` decodes an uploaded file to 16 kHz mono PCM and
feeds it in 250 ms frames through the same `AudioChunker` (500 ms / 250 ms
overlap) → VAD → `run_inference_job` (SER → ASR debounce → ASR → toxicity →
decision) used by the live worker, so offline and live decisions are
identical. Triggered decisions are persisted; the response carries them as
`ModerationEvent`s plus a most-severe summary.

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
| SER | < 30 ms (mock) / < 150 ms (real) | Runs on every chunk; measured ≈ 24 ms p50 / 30 ms p95 per 500 ms chunk (int8, see below) |
| Whisper (tiny, CPU) | < 500 ms | Runs only when SER triggers |
| Toxicity | < 80 ms (mock) / < 100 ms (real) | Runs only when ASR succeeds |
| Decision Engine | < 20 ms | Pure logic, no IO |
| Dashboard Update | < 50 ms | — |
| **End-to-end (full path)** | **< 1 000 ms** | SER + ASR + Toxicity + Decision |

These targets may evolve as the system matures.

## Measured SER latency (2026-10-09)

`python -m shield_models.benchmarks.benchmark_ser --precision {int8,fp32} --runs 500`
— `SERInference.predict` on a 0.5 s chunk, batch 1, warm (20 warm-up calls),
onnxruntime 1.29.0 CPU provider with default intra-op threads.

Hardware: 11th Gen Intel Core i5-1155G7 @ 2.50 GHz (4 cores / 8 threads),
15 GB RAM, Linux, `powersave` governor, laptop with other workloads running
(load average 2–5).

| Model | p50 (median of 5 runs) | p95 (median of 5 runs) | p50 range | p95 range | Process RSS | File |
|-------|------------------------|------------------------|-----------|-----------|-------------|------|
| `ser_w2v_full_int8.onnx` (default) | 24.1 ms | 30.0 ms | 13.8–37.6 ms | 15.7–51.8 ms | ≈ 895 MB | 58 MB |
| `ser_w2v_full.onnx` (fallback) | 26.9 ms | 35.4 ms | 17.6–34.2 ms | 29.1–53.7 ms | ≈ 970 MB | 126 MB |

Both are well inside the 150 ms real-model budget and below 10 % of real time
(RTF ≈ 0.05).  int8 is only ~10 % faster here, but it is half the size and
~80 MB lighter in RAM, so it stays the default.  Run-to-run spread is large
on this laptop (CPU frequency scaling + background load); re-measure on the
demo machine.  Most of the RSS (~740 MB) is the `shield_models.inference`
import (torch/transformers/pandas pulled in by other modules), not SER: the
int8 session itself adds ~100 MB.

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
The window is cut from `RollingAudioBuffer.recent_audio()` when the chunk is
enqueued, so worker lag never shifts it.

## ASR Debounce

Chunks overlap by 250 ms, so consecutive triggered chunks would send almost
identical 4 s windows to Whisper.  The worker's `AsrDebouncer` instead:

- starts each ASR window where the previous ASR window ended (windows never overlap), and
- skips ASR until at least `PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS` (default 1.0 s)
  of untranscribed audio exist (counted as `asr_debounced`).

Example — 3 s of sustained shouting produces 12 triggered chunks but only
3 Whisper calls, each on ~1 s of new audio.

---

# Live Scheduling (WebSocket)

```text
receive loop ──submit()──► per-session asyncio.Queue ──► SessionInferenceWorker
```

| Setting | Default | Effect |
|---------|---------|--------|
| `PIPELINE_INFERENCE_QUEUE_SIZE` | 8 | When full, the oldest pending chunk is dropped (`inference_dropped_overflow`) |
| `PIPELINE_STALE_CHUNK_SECONDS` | 2.0 | Chunks older than this when dequeued are dropped (`inference_dropped_stale`) |
| `PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS` | 1.0 | ASR debounce (above) |
| `PIPELINE_INFERENCE_THREADS` | 2 | Shared thread pool for blocking model calls |

Measuring SER-gating savings: `GET /status` → `metrics.pipeline_counters`
(also `GET /health` → `counters`) reports cumulative `speech_chunks`,
`ser_invocations`, `asr_invocations`, `asr_debounced` and
`asr_per_speech_chunk` (ASR calls per speech chunk; 1.0 = no savings).

---

# Failure Handling

## Model loading

Models are loaded once per process (`pipeline/factory.py`).  There is no
silent mock fallback: if any model fails to load (missing weights, Git LFS
pointer, missing dependency), the runtime is marked not ready and:

- `GET /health` → `status: "degraded"`, `pipeline.models.<stage>.error` explains why;
- `GET /health/ready` → 503;
- `/ws/audio/*` sends an `error` (`code: "models_unavailable"`) and closes with 1011;
- `POST /moderation/audio` → 503.

Mocks run only with `PIPELINE_MODE=mock`, and `/health` then reports
`pipeline.mode = "mock"`.

## Per-call failures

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

# Live Evaluation (labelled test set)

`backend/evaluation/live_eval.py` scores the whole pipeline on the team's
recordings (`datasets.md` → Live Test Set). From `backend/`, after
`git lfs pull`:

```bash
PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval --validate-only
PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval            # all clips
PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval --limit 5  # smoke run
```

`--data` defaults to `datasets/raw/live_eval`, `--out` to `<data>/results`.
`PIPELINE_MODE` defaults to `real`; `PIPELINE_MODE=mock` runs the flow
without weights (report marked as mock).

**Validation** (always first): every `annotations.csv` row must name an
existing, readable clip of ≥ 0.5 s whose file name parses as
`<speaker>_<mic>_<noise>_<category>_<NN>.wav` and agrees with the
speaker/mic/noise columns, with an SER emotion label, `toxic` 0/1, a
transcript and no duplicate. Failing rows are excluded and listed
(`--strict` exits 1 instead). Warnings, kept: labels different from the
category defaults, non-16 kHz-mono audio (resampled), clips without a row.

**Path**: each clip is a fresh session replayed exactly like
`POST /sessions/{id}/analyze`: 250 ms frames → `AudioChunker` → VAD →
`run_inference_job` (SER → ASR debounce → ASR → toxicity → decision), no
persistence. Two extra calls per clip sit outside the moderation path:
toxicity on the annotated transcript, and Whisper on the whole clip
(`ModerationPipeline.transcribe`) followed by toxicity.

**Metrics** (`summary.json` / `summary.md`, plus `per_clip.csv` and
`per_clip.json` with every chunk's SER scores and decisions):

| Metric | Definition |
|--------|------------|
| SER accuracy, confusion matrix | Clip emotion = argmax of the mean SER probabilities over the clip's VAD speech chunks (`none` without speech) |
| Toxicity P/R/F1 | toxic = label `toxic` or `offensive`; three inputs: `ground_truth_text`, `asr_text` (whole-clip Whisper), `pipeline` (any gated decision toxic) |
| WER | Whole-clip Whisper vs annotated transcript; lower-cased, punctuation stripped; corpus WER = edits ÷ reference words |
| Expected-action accuracy | Clip action = most severe decision (mute > mask > flag_for_review > warn > allow; allow if nothing triggered) vs the category's expected action; also reported without `calm_toxic`, and `calm_toxic_caught` = share of calm insults acted on anyway |
| Trigger rate | Triggered ÷ speech chunks, and share of clips with any trigger |
| Compute savings | 1 − ASR calls ÷ speech chunks (the gate plus the debounce) |
| Latency p50/p95 | SER per speech chunk; ASR, toxicity, pipeline total per decision; whole-clip ASR; real-time factor. Model time only: queueing and delivery are `decision_latency.py`'s job |

Every metric is also broken down per speaker, mic, noise and category. The
report records hardware, git commit, the loaded models (file names, sizes,
SHA-256) and the pipeline thresholds.

**Latency on real speech**: `--concat-for-latency DIR [--categories ...]`
(default `angry_clean angry_toxic`, optional `--gap` seconds of silence)
joins those clips into `DIR/concat_<categories>.wav` and prints the
`evaluation.decision_latency --wav` command to run on it
(`delay-buffer-intercept.md`).

First smoke run (2026-10-09, i5-1155G7, 3 `calm_clean` clips of one
speaker; not a result): plumbing works, WER 0.04, SER p50 15 ms, Whisper
p50 272 ms, savings 0.86, real-time factor 0.23 — but all three calm clips
were classified `fearful` and got `warn`. Watch the `calm_clean` row once
the full set is recorded.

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