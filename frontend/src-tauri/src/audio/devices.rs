//! Device enumeration — lists available audio input/output devices via cpal.

use cpal::traits::{DeviceTrait, HostTrait};

/// Return the names of all available audio input devices.
///
/// Used by the frontend's device-selector UI.  Returns an empty list rather
/// than an error if enumeration fails (graceful degradation).
#[tauri::command]
pub fn get_audio_devices() -> Vec<String> {
    let host = cpal::default_host();

    let mut names: Vec<String> = host
        .input_devices()
        .map(|devices| {
            devices
                .filter_map(|d| d.name().ok())
                .collect()
        })
        .unwrap_or_default();

    // Deduplicate (some hosts surface the same device multiple times).
    names.dedup();
    log::debug!("[devices] enumerated {} input devices", names.len());
    names
}
