# Frontend — Native Audio IPC Bridge

This document defines the contract between the React frontend and the Native Shell (Tauri) module for audio capture.

The authoritative frontend implementation is:

```
frontend/src/services/nativeAudioBridge.ts
frontend/src/hooks/useNativeAudio.ts
frontend/src/hooks/useAudioStream.ts   (one capture, owned by AudioStreamProvider)
frontend/src/context/AudioStreamContext.tsx  (entry point for all UI consumers)
```

Pages read capture state with `useAudioStreamContext()`. The provider sits above
the routes (`App.tsx`) because `useAudioStream` stops capture when its owner
unmounts: owned by a page, leaving that page silently stopped moderation.

---

# Overview

Raw audio capture is owned entirely by the **Native Shell** (Tauri / Rust `src-tauri/`).

The frontend does NOT call any browser audio APIs (`getUserMedia`, `MediaRecorder`) in production.

It instead receives PCM audio chunks from the native shell through Tauri IPC events, then forwards them to the FastAPI backend via the WebSocket connection.

```text
Native Shell (Rust)
      │
      │  audio_chunk event (250ms PCM)
      ▼
nativeAudioBridge.ts (TypeScript)
      │
      │  ArrayBuffer
      ▼
WebSocket → FastAPI Backend
```

---

# Input level

Both capture paths publish each frame's normalised RMS (`rms / 32768`) to
`src/services/inputLevel.ts`; `chunk_processed` / `chunk_filtered` mark what the
backend heard. `components/InputLevelMeter` shows the level against the speech
mark of the backend's VAD engine (`/health` `pipeline.config.vad_engine`,
`micCalibration.speechThresholdRms`). That mark is −44 dBFS for `webrtc` and
0.015 RMS ≈ −36 dBFS for the energy engines, or when the backend does not report
an engine. The meter warns when the input stays below the mark for 5 s, or when
the backend has heard no speech for 10 s. Tests:
`src/services/__tests__/inputLevel.test.ts`.

**Calibrate microphone** (Settings → Audio Capture, `components/MicCalibration`).
The user reads a sentence for 5 s while the app's capture runs; if it was not
running, calibration starts it and stops it again afterwards. In
`services/micCalibration.ts`, the speech level is the RMS of the loudest 30% of
frames. It is judged against the engine's mark and steered towards −26 dBFS:
`ok`, `too_quiet`, `too_loud` (a frame at ≥ −3 dBFS) or `no_signal`
(≤ −60 dBFS). The result also says whether the backend called any chunk speech
during the test. The native shell has no input-gain control, so the app
recommends a gain change instead of setting one: a `pactl set-source-volume`
command on Linux, or the Sound-settings path on Windows and macOS. The −44 dBFS
WebRTC mark comes from validation: 95% of speech chunks were kept with the
loudest chunk at −44 dBFS (`decisions.md` D21). Tests:
`src/services/__tests__/micCalibration.test.ts`,
`src/components/__tests__/micCalibration.test.tsx`.

---

# Tauri IPC Commands

The Native Shell must expose the following Tauri commands.

## `request_audio_permission`

Request OS-level audio capture permission.

**Input**

```json
{ "source": "microphone" | "system_audio" }
```

**Output** (string)

```
"unknown" | "granted" | "denied" | "unavailable"
```

## `start_audio_capture`

Begin capturing audio from the specified source.

**Input**

```json
{ "source": "microphone" | "system_audio", "outputDevice": "CABLE Input (VB-Audio Virtual Cable)" | null }
```

`outputDevice` is where the delay-buffered, intercepted audio is played (a name
from `get_output_devices`); `null` or blank = the default output. The Settings
page stores it as `shield_output_device`. An unknown name generally falls
back to the default output. During Linux System Audio capture an unknown
explicit output disables playback, preserving capture without creating a loop.

**Output**: `void`. A failure before the stream runs **rejects** with
`"<code>: <message>"` (code ∈ `device_not_found`, `loopback_unavailable`,
`capture_failed`); the message is written for the user's OS by
`src-tauri/src/audio/guidance.rs` and names the virtual-device setup
(`scripts/setup_virtual_sink.sh` / VB-Cable / BlackHole). The frontend splits it
with `parseNativeError` (`src/services/audioDeviceGuidance.ts`). Failures after
the stream runs arrive as `capture_error`; non-fatal fallbacks as
`capture_warning`.

## `stop_audio_capture`

Stop all active audio capture.

**Input**: none

**Output**: `void`

## `get_audio_devices`

Enumerate available audio input devices.

**Input**: none

**Output**: `string[]` (device name list)

## `get_output_devices`

Enumerate available audio output devices, for the "Intercepted Audio Output"
setting.

**Input**: none

**Output**: `string[]` (device name list)

On Linux, System Audio uses `parec` to capture the exact `shield_in.monitor`
source. Create it first with `scripts/setup_virtual_sink.sh up`. With System
Default selected, playback uses `pacat` and the current PulseAudio/PipeWire
default sink. With `shield_out` selected, playback uses that sink directly.
The output device list includes `shield_out` when it exists, alongside the
ALSA devices. `parec`, `pacat`, and `pactl` come from `pulseaudio-utils`
or the equivalent package. The launcher can still move existing streams
with `pactl` and adds the optional `shield_out` → earphone loopback.

## `register_moderation_decision`

Apply a backend decision to the inclusive slot range `[chunkIndex, endChunkIdx]` (absolute shell seqs). Called by `chunkDecisionBridge.ts` for every `chunk_decision` WS message (see `delay-buffer-intercept.md`).

**Input**

```json
{ "chunkIndex": 40, "endChunkIdx": 41, "action": "mute",
  "decisionTimestamp": 1760000001.2, "captureTimestamp": 1760000000.0 }
```

`captureTimestamp` is the `capture_ts` of the `audio_chunk` whose `seq == chunkIndex` (falls back to `decisionTimestamp` if no longer known).

**Output**: `string` — `"idx:Outcome"` per slot (`Intercepted` / `PassThrough` / `Late`).

## `set_playback_config`

Apply the Settings page's delay-buffer preferences (`src/services/playbackConfig.ts`).

**Input**

```json
{ "delaySeconds": 3.0, "interceptEnabled": true, "substitutionMode": "silence" | "beep" }
```

**Output**: `void`; rejects with a message for `delaySeconds` outside 0.25–10 or an unknown mode.

## `reset_playback`

Flush held audio, pending decisions and the playback sink. The seq counter is **not** rewound. Not needed (and no longer called) on WebSocket reconnect — see the index contract in `delay-buffer-intercept.md`.

---

# Tauri IPC Events

The Native Shell must emit the following Tauri events.

## `audio_chunk`

Emitted every 250ms while capture is active.

**Payload**

```typescript
interface AudioChunkPayload {
  data: number[];       // raw PCM bytes as a JSON array (16 kHz mono i16, 8 000 bytes)
  timestamp: string;    // Unix seconds (legacy string form)
  source: "microphone" | "system_audio";
  seq: number;          // 0-based shell slot == DelayBuffer index; never rewound
  capture_ts: number;   // Unix seconds (ms precision) the chunk entered the delay buffer
}
```

The webview sends each chunk as `[uint32 LE seq][PCM]` and records `seq → capture_ts` for the decision bridge (recorded even while paused, since the chunk is buffered either way).

> **Note:** `data` is serialized as a `number[]` rather than `Uint8Array` because Tauri's default JSON serializer does not support binary arrays. The frontend converts it back with `new Uint8Array(chunk.data).buffer` before forwarding to the WebSocket.

## `capture_error`

Emitted when the running capture stream fails (device unplugged, driver error).
Start failures reject `start_audio_capture` instead (see above).

**Payload**

```typescript
interface CaptureErrorPayload {
  code: NativeAudioErrorCode;
  message: string;
}
```

**Error codes and their causes:**

| Code | Cause |
|------|-------|
| `permission_denied` | OS TCC or permission dialog rejected |
| `device_not_found` | No suitable audio device enumerated |
| `loopback_unavailable` | System-audio loopback not available (virtual driver not installed) |
| `driver_not_installed` | Required audio driver missing (e.g. BlackHole on macOS) |
| `capture_failed` | Generic capture failure (device disconnected, etc.) |
| `tauri_unavailable` | `window.__TAURI__` not present (browser dev mode — stub only) |

## `capture_warning`

Emitted when capture starts but with a fallback the user should fix. Same
payload shape (`{ code, message }`, `NativeAudioWarning` in `src/types`);
capture keeps running. The UI shows it as an amber `NativeWarningBanner`.

| Code | Cause |
|------|-------|
| `loopback_fallback` | `system_audio` requested, no monitor/loopback input: the default input is captured instead on hosts using CPAL loopback enumeration |
| `output_device_missing` | The Settings "Intercepted Audio Output" device is gone; the default output is used |
| `playback_loop_guard` | Capturing a monitor of the default output: local playback is off to avoid an echo |
| `no_output_device` | Output is missing or playback failed. Moderation continues without censored playback |

---

# Audio Chunk Contract

The native shell and the backend share a **250ms chunk cadence**.

| Property | Value |
|----------|-------|
| Chunk duration | 250ms |
| Format | Raw PCM (16-bit, 16 kHz, mono) — the shell downmixes/resamples devices that run at other rates, channel counts or sample formats |
| Serialization | `number[]` (JSON array of bytes) |
| WebSocket transport | Binary frame (`ArrayBuffer`) |

The frontend reconstructs the `ArrayBuffer` and sends it as a binary WebSocket frame.

---

# Dev Mode Fallback

When `window.__TAURI__` is **absent** (plain browser / `npm run dev`):

1. `isTauri()` returns `false`
2. `nativeAudioBridge.startCapture()` immediately calls `onError` with code `tauri_unavailable`
3. `useAudioStream` falls back to the `useBrowserAudioStream` implementation, which captures the mic with `navigator.mediaDevices.getUserMedia` + Web Audio (`AudioContext` → `ScriptProcessorNode`, routed through a muted gain)
4. The `AudioSessionControls` component shows an informational banner explaining the limitation

No code crashes. The browser fallback sends **exactly the native wire format** — it does not use `MediaRecorder`, whose `audio/webm` output the backend cannot read:

```text
[uint32 LE seq][250 ms of 16 kHz mono signed 16-bit LE PCM]   (4 + 8000 bytes)
```

`src/services/pcmFramer.ts` (`PcmFramer`) linearly resamples the context's native rate (44.1 / 48 kHz) to 16 kHz, cuts 4000-sample frames and prepends the seq header:

| Rule | Browser fallback behaviour |
|------|----------------------------|
| `seq` origin | 0 at each `startStreaming()` from idle (one framer per capture session) |
| `seq` monotonic | +1 per frame, never rewound |
| WS not connected | Frame is produced but not sent, so its seq is consumed and the backend counts it as dropped — same as the native path |
| Pause | `AudioContext.suspend()` — no audio is captured, so no seqs are consumed and a pause is **not** a drop |
| Decision bridge | Not started — there is no `DelayBuffer` to intercept in the browser, so decisions are display-only |

The backend enforces the format explicitly (`backend/controllers/websocket.py`): a frame starting with the webm/Matroska EBML magic (`1A 45 DF A3`) closes the socket with **1003 Unsupported Data**, and a payload that is not a whole number of i16 samples is dropped with a warning — neither is ever read as a seq, so neither inflates `dropped_chunks`.

Tests: `frontend/src/services/__tests__/pcmFramer.test.ts` (framing, seq, resampling) and `backend/tests/test_index_contract.py` (webm rejection, partial-sample frames).

---

# Overlay Mode

The Tauri window can enter a compact always-on-top overlay mode.

Frontend control: `src/components/OverlayToggle/OverlayToggle.tsx`

**Tauri APIs used:**

Window logic: `src/services/overlayWindow.ts` (`enterOverlay` / `exitOverlay`).

| API | Purpose |
|-----|---------|
| `window.setMinSize(null)` | Lift the 900×600 minimum from `tauri.conf.json` — otherwise the OS clamps the resize and nothing changes |
| `window.setSize(LogicalSize)` | Resize to 380×260 logical px (same look on HiDPI) |
| `window.setResizable(false)` | Lock size in overlay mode |
| `window.setAlwaysOnTop(true)` | Pin window above all other apps |

Capabilities (`src-tauri/capabilities/default.json`): `core:window:allow-set-always-on-top`,
`allow-set-size`, `allow-set-min-size`, `allow-set-resizable` (getters such as
`innerSize` / `scaleFactor` are in `core:window:default`).

On exit the previous inner size (kept in memory, never below 900×600) and the
minimum are restored. A failed switch is shown under the button
(`overlayErrorMessage`) and the window is put back into normal mode.

Layout: `setOverlayMode()` (same file) flips a small store; `AppLayout` then
renders `components/OverlayView` instead of the navbar and page — the
protection status, the last action and the last three utterances, sized for
380×260. Capture keeps running (it is owned by `AudioStreamProvider`). The
pre-overlay size is kept at module level because the toggle that enters
overlay (navbar) is not the one that exits it (OverlayView).

---

# Live Intercept & Delay Buffer Settings

The frontend provides operator controls for configuring client-side live interception in `src/pages/SettingsPage.tsx` and visualizes live intercept status in `src/pages/ConsolePage.tsx`:

| Preference Key | Description | Default |
|----------------|-------------|---------|
| `shield_delay_seconds` | Playback delay window (seconds) | `3.0` (D19; was 2.0) |
| `shield_intercept_mode` | Substitution mode (`silence` vs `beep`) | `silence` |
| `shield_enable_intercept` | Toggle live prevention delay buffer | `true` |

These are applied to the native shell with `set_playback_config` when saved and before every capture start, so the shell always runs with the saved values. `shield_intercept_mode` selects what a `mask` decision plays; `mute` always plays silence.

System Audio cannot play back into its ingress sink. Linux checks the actual
PulseAudio/PipeWire default sink before opening the output. The playback
queue discards samples while output is unavailable, and caps queued audio
at one second if a running output falls behind. This queue is separate from
the configured delay buffer.

---

# Testing Harness & Automation

Frontend unit tests are run via **Vitest**:

```bash
npm run test
```

Test coverage includes:
- `src/services/__tests__/nativeAudioBridge.test.ts` — verifies Tauri detection, permissions fallback, and error handling.
- `src/hooks/__tests__/useNativeAudio.test.ts` — verifies custom hook state transitions, capture lifecycle, and pause/stop controls.
- `src/services/__tests__/chunkDecisionBridge.test.ts` — decision forwarding with real capture timestamps; no reset on reconnect.
- `src/services/__tests__/playbackConfig.test.ts` — Settings persistence and `set_playback_config` IPC.
- `src/services/__tests__/audioDeviceGuidance.test.ts` — `"<code>: <message>"` parsing and per-OS virtual-device guidance.
- `src/services/__tests__/overlayWindow.test.ts` — overlay call order (min size lifted first) and restore.
- `src/components/__tests__/statusStates.test.tsx` — native error / warning banners.
- `src-tauri/tests/test_guidance.rs` (`cargo test`) — every OS message names its setup tool.

---

# Related Documents

- `architecture.md` — overall system architecture including the Native Shell module
- `context/repository.md` — repository structure
- `context/tech-stack.md` — technology choices

