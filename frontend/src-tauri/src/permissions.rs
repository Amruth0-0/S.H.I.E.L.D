//! Native audio permission handling.
//!
//! Always returns `"granted"` for known sources: the OS prompt fires when cpal opens
//! the stream, and a denial surfaces as `capture_error`. A signed macOS build still
//! needs the `NSMicrophoneUsageDescription` plist key.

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
    // A signed macOS bundle would need a TCC pre-flight check here.
    match source.as_str() {
        "microphone" | "system_audio" => "granted".to_string(),
        _ => {
            log::warn!("[permissions] unknown source type: {source}");
            "unavailable".to_string()
        }
    }
}
