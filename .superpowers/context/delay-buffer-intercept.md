# Delay Buffer and Live Audio Intercept

This document describes the **client-side playback delay buffer** and **live audio intercept** system introduced in Phase 2 (Issue #7).

It covers the design rationale, data flow, component responsibilities, configuration, and evaluation methodology.

---

# Problem Statement

Phase 1 established a detection-and-log pipeline: the backend processes a 500ms audio chunk and decides whether to mute or mask it.  However, the pipeline takes ~1 000 ms end-to-end, which means by the time a decision is produced the corresponding audio has already been played back to the listener.

Phase 2 solves this with a **client-side delay buffer** that holds outgoing audio back by slightly more than the worst-case pipeline latency.  Flagged segments are substituted (silenced or beeped) while still in the buffer, before the listener hears them.

---

# Architecture Overview

```text
Native Shell (Rust / cpal)
        │
        │  PCM audio  (250 ms chunks)
        ▼
  ┌─────────────────────────────────────────────┐
  │              DelayBuffer                    │
  │  Ring buffer holding configurable           │
  │  delay window (default 2.0 s)               │
  │                                             │
  │  write_cursor ──► chunks[] ──► read_cursor  │
  └──────────────────┬──────────────────────────┘
                     │  released chunk (250 ms)
                     ▼
               Interceptor
         (silence or 1 kHz beep tone)
                     │
                     ▼
            Playback / WebSocket
                     │
                     ▼
           FastAPI Backend Pipeline
                (SER → ASR → Toxicity → Decision)
                     │
                     ▼
           ModerationDecisionEvent
           (chunk_index + action)
                     │
                     ▼
           DecisionSync
   (matches decision → buffered chunk_index)
```

### Key Insight

The `write_cursor` counter increments with every captured chunk.  The backend receives the same chunk over WebSocket and returns a decision tagged with the same `chunk_index`.  `DecisionSync` uses this index to substitute the still-buffered chunk before `read_cursor` advances past it.

**Session reset rule:** the backend recreates its chunk index space (`AudioChunker.chunk_counter`, counters, indices) on every new `/ws/audio/{session_id}` connection, while the shell's `write_cursor` spans the lifetime of `start_audio_capture`.  To keep the two index spaces aligned, the webview invokes the `reset_playback` IPC command on `connection_established`, which calls `DelayBuffer::reset`, `DecisionSync::reset`, and `PlaybackSink::reset` — discarding pre-reconnect audio and rewinding every cursor to 0.

---

# Native Shell Modules

## `config.rs`

Configurable parameters for the delay buffer.

| Field | Default | Description |
|-------|---------|-------------|
| `delay_seconds` | `2.0` | Audio held back before playback |
| `sample_rate` | `16 000` | Hz |
| `fade_samples` | `128` | Samples for linear fade at splice boundaries |

The default 2.0 s was chosen to cover the p99 pipeline latency (~800–1 000 ms) with a 2× safety margin.  It should be validated against real measurements and updated via `DelayBufferConfig` at runtime.

## `delay_buffer.rs`

Ring buffer (`VecDeque`) of 250 ms PCM chunks.

- `push_chunk(chunk)` → returns the oldest buffered chunk once `buffered_bytes >= delay_bytes`.  Returns `None` while the buffer is still filling.
- `write_cursor` / `read_cursor` — monotonically increasing indices used for decision synchronisation.

## `intercept.rs`

Substitutes flagged audio before release.

- `SubstitutionKind::Silence` — replaces chunk with all-zero bytes.
- `SubstitutionKind::Beep` — replaces chunk with a 1 kHz sine wave at 50 % amplitude.
- Linear fade-in / fade-out over `fade_samples` at splice boundaries to avoid audible clicks.

## `decision_sync.rs`

Matches incoming backend decisions to buffered chunks.

- `register_decision(event, read_cursor)` — inserts a pending substitution or logs a late decision.
- `consume_pending(chunk_index)` — called when a chunk is about to be released; returns `Some(kind)` if substitution is needed.
- Tracks `intercept_count`, `late_count`, `no_decision_count` for evaluation.

### Late-Decision Fallback

When a decision arrives with `chunk_index < read_cursor` (chunk already left the buffer), the system falls back to **Phase 1 post-hoc mode**: the decision is logged at `WARN` level with the `[LATE_DECISION]` prefix and no audio substitution is attempted.

This strategy was chosen because:
1. It preserves audio quality — never silences audio based on stale data.
2. It produces a complete audit trail for every flagged segment regardless of timing.
3. Late events are logged distinctly, enabling accurate miss-rate calculation.

---

# Backend Modules

## `pipeline/latency_logger.py`

Wraps every `ModerationDecision` in a `LatencyRecord` and emits a `[LATENCY]` JSON log line.  Used by `latency_analysis.py` for offline analysis.

Fields: `session_id`, `chunk_index`, per-stage latencies, `total_latency_ms`, `action`, `pipeline_path`.

## `evaluation/latency_analysis.py`

CLI script to parse `[LATENCY]` log lines and compute p50/p95/p99 distributions.

- Recommends a buffer length: `min(3 000, max(1 500, p99_total_ms × 1.2))`
- Produces a formatted ASCII report for the research paper.

## `evaluation/intercept_evaluation.py`

CLI script to evaluate intercept effectiveness from a JSONL events file.

- **Miss rate**: toxic segments that left the buffer before intercept.
- **False-mute rate**: safe segments incorrectly intercepted.
- **Buffer-length trade-off table**: compares 1 500 ms / 2 000 ms / 2 500 ms configurations.

---

# IPC Contract Addendum

This feature introduces a new IPC event direction: **backend → native shell** (decision feedback).

Because Issue #5 / Native Shell have not yet finalised the IPC contract, the decision feedback channel shape must be agreed jointly before final integration.  The `ModerationDecisionEvent` struct in `decision_sync.rs` defines the expected payload:

```typescript
// Proposed Tauri IPC event: "moderation_decision"
interface ModerationDecisionPayload {
  chunk_index: number;       // matches write_cursor at capture time
  action: string;            // "allow" | "warn" | "mask" | "mute" | "flag_for_review"
  decision_timestamp: number; // Unix epoch seconds
  capture_timestamp: number;  // Unix epoch seconds (from audio_chunk timestamp)
}
```

This is a **proposal**, not a final contract.  The shape must be ratified with whoever owns Issue #5/Native Shell before implementation of the IPC wiring.

---

# Evaluation Methodology

## Metrics

| Metric | Definition |
|--------|-----------|
| Miss rate | Toxic segments that left the buffer before intercept (late decision) |
| False-mute rate | Safe segments incorrectly silenced/beeped (requires ground-truth labels) |
| Perceived delay | Buffer delay measured by a human listener (target: ≤ 2.5 s) |
| Intercept latency | Decision latency − buffer delay at intercept time |

## Buffer-Length Trade-off

Compare 1.5 s / 2.0 s / 2.5 s buffer lengths against the same test session to produce a latency/accuracy trade-off table.  The `intercept_evaluation.py` script generates this table automatically.

## Perceived Delay Acceptability

A 2 s delay falls within the range used by broadcast television (7 s) and is below the threshold that makes conversation feel artificial.  Per [ITU-T G.114](https://www.itu.int/rec/T-REC-G.114), one-way delay up to 150 ms is preferred; up to 400 ms is acceptable for most applications.  For moderation (not conversation quality), a 2 s delay is an acceptable trade-off and is documented as such.

---

# Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `DELAY_BUFFER_SECONDS` | `f64` | `2.0` | Audio delay window |
| `DELAY_BUFFER_FADE_SAMPLES` | `usize` | `128` | Splice fade length |

These can be set at application startup via `DelayBufferConfig`.  A future Tauri IPC command (`set_buffer_delay`) can expose runtime tuning without restart.

---

# Files Added

```text
frontend/src-tauri/src/
  config.rs            — DelayBufferConfig
  delay_buffer.rs      — Ring buffer
  intercept.rs         — Audio substitution
  decision_sync.rs     — Decision/chunk matching + late-decision handling

frontend/src-tauri/tests/
  test_delay_buffer.rs — Unit tests

backend/pipeline/
  latency_logger.py    — Structured latency logging

backend/evaluation/
  __init__.py
  latency_analysis.py  — p50/p95/p99 computation + buffer recommendation
  intercept_evaluation.py — Miss rate / false-mute rate / trade-off table

backend/tests/
  test_latency_logger.py — Unit tests
```

---

# Related Documents

- `architecture.md` — overall system architecture
- `inference-pipeline.md` — pipeline latency targets
- `frontend-native-bridge.md` — IPC contract between Rust shell and React frontend
- `tech-stack.md` — technology choices
