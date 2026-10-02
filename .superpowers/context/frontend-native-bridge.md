# Frontend — Native Audio IPC Bridge

This document defines the contract between the React frontend and the Native Shell (Tauri) module for audio capture.

The authoritative frontend implementation is:

```
frontend/src/services/nativeAudioBridge.ts
frontend/src/hooks/useNativeAudio.ts
frontend/src/hooks/useAudioStream.ts   (entry point for all UI consumers)
```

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
{ "source": "microphone" | "system_audio" }
```

**Output**: `void` (errors emitted via `capture_error` event)

## `stop_audio_capture`

Stop all active audio capture.

**Input**: none

**Output**: `void`

## `get_audio_devices`

Enumerate available audio input/output devices.

**Input**: none

**Output**: `string[]` (device name list)

---

# Tauri IPC Events

The Native Shell must emit the following Tauri events.

## `audio_chunk`

Emitted every 250ms while capture is active.

**Payload**

```typescript
interface AudioChunkPayload {
  data: number[];       // raw PCM bytes as a JSON array
  timestamp: string;    // ISO 8601
  source: "microphone" | "system_audio";
}
```

> **Note:** `data` is serialized as a `number[]` rather than `Uint8Array` because Tauri's default JSON serializer does not support binary arrays. The frontend converts it back with `new Uint8Array(chunk.data).buffer` before forwarding to the WebSocket.

## `capture_error`

Emitted when a non-recoverable capture error occurs.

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

---

# Audio Chunk Contract

The native shell and the backend share a **250ms chunk cadence**.

| Property | Value |
|----------|-------|
| Chunk duration | 250ms |
| Format | Raw PCM (16-bit, 16 kHz, mono) |
| Serialization | `number[]` (JSON array of bytes) |
| WebSocket transport | Binary frame (`ArrayBuffer`) |

The frontend reconstructs the `ArrayBuffer` and sends it as a binary WebSocket frame.

---

# Dev Mode Fallback

When `window.__TAURI__` is **absent** (plain browser / `npm run dev`):

1. `isTauri()` returns `false`
2. `nativeAudioBridge.startCapture()` immediately calls `onError` with code `tauri_unavailable`
3. `useAudioStream` falls back to the `useBrowserAudioStream` implementation, which uses `navigator.mediaDevices.getUserMedia` and `MediaRecorder`
4. The `AudioSessionControls` component shows an informational banner explaining the limitation

No code crashes. The browser fallback streams audio in `audio/webm` chunks via WebSocket in exactly the same binary frame format, so the backend receives compatible data in dev mode.

---

# Overlay Mode

The Tauri window can enter a compact always-on-top overlay mode.

Frontend control: `src/components/OverlayToggle/OverlayToggle.tsx`

**Tauri APIs used:**

| API | Purpose |
|-----|---------|
| `window.setAlwaysOnTop(true)` | Pin window above all other apps |
| `window.setSize(PhysicalSize)` | Resize to 380×260 |
| `window.setResizable(false)` | Lock size in overlay mode |

When overlay mode is exited, the previous window dimensions are restored from `sessionStorage`.

CSS targeting: `[data-overlay="true"]` on the root AppLayout `<div>`.

---

# Live Intercept & Delay Buffer Settings

The frontend provides operator controls for configuring client-side live interception in `src/pages/SettingsPage.tsx` and visualizes live intercept status in `src/pages/ConsolePage.tsx`:

| Preference Key | Description | Default |
|----------------|-------------|---------|
| `shield_delay_seconds` | Playback delay window (seconds) | `2.0` |
| `shield_intercept_mode` | Substitution mode (`silence` vs `beep`) | `silence` |
| `shield_enable_intercept` | Toggle live prevention delay buffer | `true` |

---

# Testing Harness & Automation

Frontend unit tests are run via **Vitest**:

```bash
npm run test
```

Test coverage includes:
- `src/services/__tests__/nativeAudioBridge.test.ts` — verifies Tauri detection, permissions fallback, and error handling.
- `src/hooks/__tests__/useNativeAudio.test.ts` — verifies custom hook state transitions, capture lifecycle, and pause/stop controls.

---

# Related Documents

- `architecture.md` — overall system architecture including the Native Shell module
- `context/repository.md` — repository structure
- `context/tech-stack.md` — technology choices

