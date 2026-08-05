---
name: system-audio-capture
description: Capture OS-level system audio (e.g. a Discord call) via loopback, not just the microphone.
---

# System Audio Capture

## Goal

Capture audio _output_ from other applications — a Discord/Meet/Zoom call, for example — using OS-level loopback APIs, and forward it into the existing 250ms chunk pipeline unchanged. This is the capability a browser tab fundamentally cannot provide.

---

## When to Use

Use this skill when:

- Implementing or modifying loopback audio capture
- Debugging missing/garbled system audio
- Adding support for a new OS or audio backend
- Normalizing captured audio into the pipeline's expected chunk format

---

## Before You Start

Read:

- `AGENTS.md` (`.superpowers/agents/README.md`)
- `.superpowers/context/architecture.md`
- `.superpowers/context/inference-pipeline.md`
- `.superpowers/context/tech-stack.md`

Adopt:

- Native Shell Engineer

---

## Workflow

### 1. Choose the Right Backend Per OS

- Windows: WASAPI loopback (via `cpal` or direct WASAPI bindings)
- macOS: Core Audio + a virtual driver (e.g. BlackHole) — required due to OS sandboxing restrictions
- Linux: PulseAudio/PipeWire monitor source

Do not assume one implementation works across all three — isolate each behind a common trait/interface.

---

### 2. Capture Without Blocking the UI

Audio capture must run on its own thread/task. Never block the Tauri main thread.

---

### 3. Normalize Output

Convert captured audio into the same format the backend already expects (250ms binary chunks). The FastAPI/WebSocket contract should require zero changes regardless of capture source.

---

### 4. Handle Device Changes Gracefully

Support

- No audio device available
- Device disconnected mid-session
- Permission denied
- User has multiple output devices (let them pick, or default sensibly)

---

### 5. Test

Verify

- Capture actually reflects call audio, not just silence/mic bleed
- Chunking timing stays consistent with the 250ms contract
- Latency added by the capture layer stays within the overall < 1 second budget
- Graceful behavior when no loopback device is available

---

## Best Practices

- Keep capture logic OS-isolated behind one interface.
- Measure and log the latency this layer adds — it eats into the existing < 1 second budget.
- Never silently drop audio on error — surface it to the user.

---

## Common Mistakes

- Capturing the microphone instead of system output by mistake
- Assuming macOS loopback works without a virtual audio driver
- Blocking the UI thread during capture
- Reshaping the chunk format instead of matching the existing contract

---

## Templates

- `templates/native-shell-module.md` (add once first module ships)

---

## Expected Output

- OS-isolated loopback capture module
- Chunk output matching the existing 250ms contract
- Documented per-OS setup requirements
- Tests for device-unavailable and permission-denied paths
