---
name: build-native-shell
description: Package the React dashboard inside a Tauri native application with an overlay window.
---

# Build Native Shell

## Goal

Wrap the existing React frontend in a Tauri desktop shell, adding a native window, an always-on-top overlay mode usable during voice calls, and OS-level permissions handling — without rewriting the React application.

---

## When to Use

Use this skill when:

- Setting up or modifying the Tauri shell (`src-tauri/`)
- Adding or changing the overlay window
- Wiring native permissions (mic, system audio, overlay)
- Building the IPC bridge between Rust and React
- Configuring packaging, installers, or auto-update

---

## Before You Start

Read:

- `AGENTS.md` (`.superpowers/agents/README.md`)
- `.superpowers/context/tech-stack.md`
- `.superpowers/context/architecture.md`
- `.superpowers/context/coding-standards.md`

Adopt:

- Native Shell Engineer

---

## Workflow

### 1. Keep the React App Untouched Where Possible

The frontend should build and run the same way it does today. Tauri wraps the existing `dist/` output — avoid frontend-specific code paths for "native vs web" unless strictly necessary.

---

### 2. Define the IPC Contract First

Before writing capture code, define the Rust → React event shape. Mirror the existing WebSocket event types (`ModerationEvent`, audio chunk format) so downstream code doesn't need to branch on transport.

---

### 3. Implement the Overlay Window

- Always-on-top, minimal chrome
- Should not steal focus from the call/game underneath
- Provide a way to toggle visibility without closing the session

---

### 4. Handle Native Permissions Per OS

- Windows: microphone + loopback typically need no extra user prompt beyond the OS mic permission
- macOS: system audio capture requires a virtual audio driver (e.g. BlackHole) due to sandboxing — document the setup step for the user
- Linux: PipeWire/PulseAudio permissions vary by distro — fail gracefully with a clear message

---

### 5. Test

Verify

- App launches and renders the dashboard correctly
- Overlay toggles without disrupting the underlying call
- Permission-denied and device-unavailable states show a clear message, not a silent failure
- Auto-update path (if configured) does not corrupt local session data

---

## Best Practices

- Keep all OS-specific code behind one stable Rust interface.
- Never duplicate business logic in the native layer — forward data, don't interpret it.
- Log permission and device errors distinctly from network errors.

---

## Common Mistakes

- Rewriting frontend logic instead of wrapping it
- Overlay stealing focus or blocking input to the underlying app
- Assuming macOS system audio "just works" without a virtual driver
- Mixing IPC event shapes with WebSocket event shapes instead of reusing one contract

---

## Templates

- `templates/native-shell-module.md` (add once first module ships)

---

## Expected Output

- Working Tauri shell wrapping the existing dashboard
- Documented per-OS setup steps
- Tests for permission and device-error states
- Documentation updates in `context/tech-stack.md` / `context/deployment.md` if packaging steps change
