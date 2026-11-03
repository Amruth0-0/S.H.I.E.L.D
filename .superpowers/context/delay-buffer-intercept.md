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
  │  delay window (default 3.0 s)               │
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

### Index Contract (authoritative)

One index space spans shell, webview and backend:

| Rule | Detail |
|------|--------|
| Unit | One 250 ms, 16 kHz mono i16 chunk ("slot"), 8 000 bytes |
| Index | `seq`: **0-based**, assigned by `PlaybackPipeline` as the `DelayBuffer` write cursor under the same lock that buffers the chunk — so `seq` **is** the buffer slot |
| Lifetime | Never rewound: not on WS reconnect, not on `stop`/`start_audio_capture`, not on `reset_playback` (those only flush held audio). Only an app restart starts again at 0 |
| Wire | `[uint32 LE seq][PCM]` binary frame (webview packs `audio_chunk.seq`) |
| Backend window | `AudioChunker` maps each 500 ms window to the seqs whose bytes it holds: frames `s`, `s+1` → `(s, s+1)` |
| Ranges | `start_chunk_idx` / `end_chunk_idx` are an **inclusive** range of absolute seqs, end to end (DB, WS payload, `register_moderation_decision`) |
| ASR window | When ASR runs on a rolling window ending at the triggering chunk, the range is extended back to cover it (`asr_window_range`); fast-path decisions keep the triggering range |
| Gaps | A seq gap (frames lost upstream) drops the partial window, so no window straddles it, and is counted in `dropped_chunks` |

Consequences:

- **Reconnects need no reset.** A new `/ws/audio/{session_id}` connection gets a fresh `AudioChunker`, but it reads absolute seqs from the frame headers, so its decisions still name the right slots. The webview no longer calls `reset_playback` on `connection_established` (rewinding there raced with in-flight frames and stale decisions).
- **Flushes are safe.** `PlaybackPipeline::flush` (stop/start capture, delay change, `reset_playback`) drops held audio and pending decisions but keeps the cursor, so any decision for a flushed slot resolves as `Late` and can never hit a later slot.
- Tests: `frontend/src-tauri/tests/test_index_contract.rs` (capture-style sessions → offending slot silenced) and `backend/tests/test_index_contract.py` (seq-tagged frames over `/ws/audio` → decision indices), across a reconnect, a restart and a gap.

---

# Native Shell Modules

## `config.rs`

Configurable parameters for the delay buffer.

| Field | Default | Description |
|-------|---------|-------------|
| `delay_seconds` | `2.0` | Audio held back before playback |
| `sample_rate` | `16 000` | Hz |
| `fade_samples` | `128` | Samples for linear fade at splice boundaries |

The default is 3.0 s (`decisions.md` D19; 2.0 s before that, D8). With utterance windows a decision covers up to 4 s of speech, so a longer hold leaves more of each flagged range still muteable: 73% at 3.0 s against 46% at 2.0 s (D16).  At runtime it is set from the Settings page via `set_playback_config` (see Configuration).

Note: a chunk is released on the push that brings `buffered_bytes` to `delay_bytes`, so the effective hold is `delay_seconds − 250 ms` (11 slots at the 3.0 s default).

## `delay_buffer.rs`

Ring buffer (`VecDeque`) of 250 ms PCM chunks.

- `push_indexed(seq, chunk)` → returns the oldest buffered `(seq, chunk)` once `buffered_bytes >= delay_bytes`; `None` while filling.  `push_chunk(chunk)` is the same with `seq = write_cursor`.
- `write_cursor` = last pushed seq + 1; `read_cursor` = last released seq + 1 (every index below it has been played).
- `reset_to(next_seq)` flushes without rewinding; `reset()` (rewind to 0) is for tests only.

## `playback.rs`

`PlaybackPipeline` = `DelayBuffer` + `DecisionSync` + `Interceptor` + `PlaybackConfig`, shared app-wide in `CaptureState` (one instance ⇒ one seq counter).

- `on_captured_frame(seq, chunk)` — buffer the chunk; on release substitute it if a decision is pending for exactly that seq.
- `register_range(start, end, action, decision_ts, capture_ts)` — per-slot registration over the inclusive range.
- `set_config(PlaybackConfig)` — delay / intercept enable / mask substitution; a change of effective delay flushes held audio.
- `flush()` — drop held audio + pending decisions, keep the index space.

## `audio/dsp.rs` and `audio/routing.rs`

- `FrameAssembler` downmixes and linearly resamples any capture format (e.g. 48 kHz stereo f32) to 16 kHz mono i16 and cuts exact 4 000-sample frames, so one `seq` is always 250 ms of wall-clock audio. `OutputResampler` converts the 16 kHz sink back to the output device's rate/channels/format.
- `feedback_loop_risk`: capturing `system_audio` from the monitor of the default output and playing back to the default output loops the delayed audio into itself. Playback is disabled for such monitors; route the source app to a dedicated null sink (`pactl load-module module-null-sink sink_name=shield_in`) and S.H.I.E.L.D. prefers that sink's monitor and plays the intercepted audio to the real output.

## `intercept.rs`

Substitutes flagged audio before release.

- `SubstitutionKind::Silence` — replaces chunk with all-zero bytes.
- `SubstitutionKind::Beep` — replaces chunk with a 1 kHz sine wave at 50 % amplitude.
- Linear fade-in / fade-out over `fade_samples` at splice boundaries to avoid audible clicks.

## `decision_sync.rs`

Matches incoming backend decisions to buffered chunks.

- `register_decision(event, read_cursor)` — inserts a pending substitution or logs a late decision.
- `consume_pending(chunk_index)` — called when a chunk is about to be released; returns `Some(kind)` if substitution is needed.
- Tracks `intercept_count`, `late_count` (late **mute/mask** slots), `late_pass_through_count` (late allow/warn — nothing to intercept), `no_decision_count`.
- `miss_rate = late_count / (intercept_count + late_count)`: the share of mute/mask slots that played before their decision arrived. Released chunks without any decision do not dilute it.

### Late-Decision Fallback

When a decision arrives with `chunk_index < read_cursor` (chunk already left the buffer), the system falls back to **Phase 1 post-hoc mode**: no audio substitution is attempted, and mute/mask decisions are logged at `WARN` level with the `[LATE_DECISION]` prefix.  `latency_ms` in that line is `decision_timestamp − capture_timestamp`, where the capture timestamp is the real `capture_ts` the shell attached to that seq's `audio_chunk` event (the webview keeps a seq → `capture_ts` map and sends it with the decision).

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

## `evaluation/decision_latency.py`

End-to-end benchmark for choosing the buffer length. It starts the backend
in-process (throwaway SQLite DB, random secrets, real models), streams a clip
through `/ws/audio` exactly as the shell does (seq-headed 250 ms frames, real
time) and times each `chunk_decision` from the end of its last slot. Unlike
`latency_analysis.py` (model time from logs), this includes queueing in the
inference worker.

```bash
cd backend
PYTHONPATH=..:. venv/bin/python -m evaluation.decision_latency --wav clip.wav --output latency.json
PYTHONPATH=..:. venv/bin/python -m evaluation.decision_latency --synthetic 90   # hardware smoke test
```

Per buffer length it reports the share of decisions arriving while their last
slot is still buffered ("in time") and the average share of each flagged range
still muteable, and names the smallest buffer with at least 95% in time. Only
clips that trigger the emotion model produce decisions.

## `evaluation/intercept_evaluation.py`

CLI script to evaluate intercept effectiveness from a JSONL events file.

- **Miss rate**: toxic segments that left the buffer before intercept.
- **False-mute rate**: safe segments incorrectly intercepted.
- **Buffer-length trade-off table**: compares 1 500 ms / 2 000 ms / 2 500 ms configurations.

---

# IPC Contract (decision feedback)

Decisions flow backend → webview → shell. The backend's per-session inference worker (`backend/services/inference_worker.py`) emits a `chunk_decision` WS message once a decision is ready (asynchronously — `chunk_processed` only acknowledges a window's own seq range and carries no action):

```json
{ "type": "chunk_decision", "chunk_id": "…", "session_id": "…",
  "start_chunk_idx": 0, "end_chunk_idx": 3, "action": "mute" }
```

The range is inclusive and absolute (shell seqs). When ASR ran, it is extended back over the transcribed window, so it ends at the triggering window's last slot.

With streaming partials (`PIPELINE_PARTIAL_ASR`, D23) an utterance that is still being spoken can get an early decision first: `"partial": true`, action `mask` or `mute`, range = the utterance so far. The whole-utterance decision follows with the full range. It is never weaker than a partial action already sent. The shell also never downgrades a pending Silence/Beep (`decision_sync.rs`), so a false early mask stays applied. The webview forwards both decisions unchanged (`partial` is not passed to the shell). `frontend/src/services/chunkDecisionBridge.ts` forwards it to the shell:

```typescript
invoke('register_moderation_decision', {
  chunkIndex: number,        // start_chunk_idx — first seq (inclusive)
  endChunkIdx: number,       // end_chunk_idx — last seq (inclusive)
  action: string,            // "allow" | "warn" | "mask" | "mute" | "flag_for_review"
  decisionTimestamp: number, // Unix seconds, when the webview received it
  captureTimestamp: number,  // Unix seconds, audio_chunk.capture_ts of chunkIndex
}) // → "idx:Outcome, ..." per slot
```

`set_playback_config` and `reset_playback` are described in `frontend-native-bridge.md`.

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

### First measurement (2026-10-09, synthetic input)

`decision_latency.py --synthetic 90` (1 s quiet + 90 s loud noise) on an Intel
Core i5-1155G7 laptop (8 CPUs), current `main`:

| Measure | Value |
|---------|-------|
| Decisions | 45 |
| Decision latency p50 / p95 / max | 784 / 4 792 / 5 314 ms |
| Whisper p50 / max (from `[LATENCY]`) | 683 / 5 000 ms (the ASR timeout) |
| SER per 0.5 s chunk, p50 | 32–46 ms |
| In time at 2.0 s / 3.0 s / 5.0 s | 71% / 89% / 93% |
| Range still muteable at 2.0 s | 49% |

The tail comes from Whisper, called with default settings: it detects the
language and, when a decode fails its quality checks, retries at up to six
temperatures, sometimes until the 5 s timeout. With bounded decoding
(`language="en"`, `temperature=0`) the same run gave p50 280 ms, p95 331 ms,
100% in time even at 1.5 s, and 90% of each range muteable at 2.0 s.

These numbers are not for the paper: noise produces empty transcripts, so the
toxicity stage cost almost nothing. Re-run with recorded speech (Phase 2) on the
demo laptop before choosing the buffer length.
`python -m evaluation.live_eval --concat-for-latency DIR` builds that speech
clip from the live test set (`inference-pipeline.md` → Live Evaluation).

### Real speech with utterance windows (2026-10-10)

`decision_latency.py --buffers 2 3 4 5` on the 284 MuTox clips (natural toxic and
clean web speech) joined with 1 s gaps, about 25 minutes streamed in real time.
`main` at PR #62: utterance windows (D11), openai-whisper `tiny`, Jigsaw toxicity.
Same laptop; the other evaluation jobs held their heavy work during the run.
Raw report: `datasets/raw/live_eval/latency_utterance/latency.json` (gitignored).

| Measure | Value |
|---------|-------|
| Decisions | 428 |
| Decision latency p50 / p95 / max (end of flagged audio → decision at the shell) | 769 / 990 / 3 603 ms |
| Pipeline model time p50 / p95 | 351 / 536 ms |

| Buffer | Decisions in time | Average share of the flagged range still muteable |
|--------|-------------------|---------------------------------------------------|
| 2.0 s | 99.3% | 56.6% |
| 3.0 s | 99.5% | 80.6% |
| 4.0 s | 100% | 96.1% |
| 5.0 s | 100% | 99.8% |

Almost every decision still arrives within 2 s. But a decision now covers a whole
utterance (up to 4 s), and the start of that utterance has often already played.
At 2.0 s only about half of each flagged range can still be muted; on the team's
recordings with fixed 1 s windows it was 97%. Choosing between 2 s and 3 s is
therefore a real trade-off between delay and how much of an insult is heard (D8).
faster-whisper `tiny.en` (D13) cut ASR time by about 20% after this run.

### faster-whisper and the 1.5 s SER gate (2026-10-11)

Re-measured in `decisions.md` D16 on the 1 480 s concatenation (heavy background
load). The share still muteable rises from 45.9% at 2.0 s to 73.4% at 3.0 s
(fallback `off`) and from 40.3% to 70.5% (fallback `idle`); decisions in time go
from 99.7% to 100% and from 98.3% to 99.4%. The default buffer is now **3.0 s**
(D19). A delay already saved in Settings is kept.

## Perceived Delay Acceptability

A 2–3 s delay falls within the range used by broadcast television (7 s) and is below the threshold that makes conversation feel artificial.  Per [ITU-T G.114](https://www.itu.int/rec/T-REC-G.114), one-way delay up to 150 ms is preferred; up to 400 ms is acceptable for most applications.  For moderation (not conversation quality), a 3 s delay is an acceptable trade-off and is documented as such.

---

# Configuration

Runtime settings come from the Settings page (`src/services/playbackConfig.ts`), are stored in localStorage, and are pushed to the shell with `set_playback_config` on save and before every capture start:

| Setting | IPC field | Default | Effect |
|---------|-----------|---------|--------|
| Delay window | `delaySeconds` (0.25–10) | `3.0` (D19; a saved value is kept) | Hold time; changing it flushes held audio |
| Enable intercept buffer | `interceptEnabled` | `true` | `false` = zero delay, decisions ignored (post-hoc) |
| Flagged segment action | `substitutionMode` | `silence` | What `mask` plays (`silence` / `beep`); `mute` is always silence |

`fade_samples` (128) is fixed at startup in `DelayBufferConfig`.

---

# Files Added

```text
frontend/src-tauri/src/
  config.rs            — DelayBufferConfig
  delay_buffer.rs      — Ring buffer
  intercept.rs         — Audio substitution
  decision_sync.rs     — Decision/chunk matching + late-decision handling
  playback.rs          — PlaybackPipeline / PlaybackConfig / PlaybackSink
  audio/dsp.rs         — Capture/playback format conversion
  audio/routing.rs     — system_audio device choice + feedback guard

frontend/src-tauri/tests/
  test_delay_buffer.rs   — Unit tests
  test_playback_e2e.rs   — Headless pipeline substitution
  test_index_contract.rs — seq ↔ slot contract across reconnect/restart
  test_audio_dsp.rs      — Resampling + routing guard

backend/pipeline/
  latency_logger.py    — Structured latency logging

backend/evaluation/
  __init__.py
  latency_analysis.py  — p50/p95/p99 computation + buffer recommendation
  intercept_evaluation.py — Miss rate / false-mute rate / trade-off table

backend/tests/
  test_latency_logger.py — Unit tests
  test_index_contract.py — seq-tagged frames over /ws/audio → decision ranges
```

---

# Related Documents

- `architecture.md` — overall system architecture
- `inference-pipeline.md` — pipeline latency targets
- `frontend-native-bridge.md` — IPC contract between Rust shell and React frontend
- `tech-stack.md` — technology choices
