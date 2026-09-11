//! Native audio permission handling.
//!
//! Returns a `NativePermissionState` string matching the frontend type union:
//! `"unknown" | "granted" | "denied" | "unavailable"`
//!
//! # Per-OS behaviour
//! - **Linux** (PulseAudio / PipeWire): No runtime permission prompt is needed.
//!   The app simply returns `"granted"` immediately; access failures surface
//!   as `capture_error` events instead.
//! - **Windows**: Microphone access is controlled by the OS privacy settings.
//!   The cpal stream construction itself triggers the OS consent dialog; we
//!   return `"granted"` and let the stream-error callback handle denial.
//! - **macOS**: TCC prompts for microphone (and screen recording for loopback).
//!   Full TCC integration requires NSBundle entitlements in the app bundle.
//!   For now we return `"granted"` on non-sandbox builds; a production macOS
//!   build should add the `NSMicrophoneUsageDescription` plist key.
//!
//! The simplification here (always returning `"granted"`) is intentional for
//! Phase 1 of the Native Shell.  Actual OS-level prompts are triggered by the
//! first `start_audio_capture` call and surfaced via `capture_error` if denied.

/// Request OS-level audio capture permission for `source`.
///
/// `source` — `"microphone"` | `"system_audio"`
#[tauri::command]
pub fn request_audio_permission(source: String) -> String {
    log::info!("[permissions] request_audio_permission source={source}");

    // On all current target platforms the permission gate is implicit:
    // the OS dialog fires when the stream is first opened by cpal.
    // We therefore return "granted" here and rely on capture_error events
    // to communicate actual denial.
    //
    // TODO(Phase 2 — macOS): integrate proper TCC pre-flight check via
    // `AVCaptureDevice.authorizationStatus(for: .audio)` via a Swift/ObjC
    // plugin when a signed macOS bundle is being distributed.
    match source.as_str() {
        "microphone" | "system_audio" => "granted".to_string(),
        _ => {
            log::warn!("[permissions] unknown source type: {source}");
            "unavailable".to_string()
        }
    }
}
