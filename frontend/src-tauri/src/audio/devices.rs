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

/// Return the names of all available audio output devices.
///
/// Used to pick where intercepted audio is played — e.g. the `shield_out`
/// virtual sink a call app uses as its microphone. Empty on failure.
#[tauri::command]
pub fn get_output_devices() -> Vec<String> {
    let host = cpal::default_host();

    let mut names: Vec<String> = host
        .output_devices()
        .map(|devices| devices.filter_map(|d| d.name().ok()).collect())
        .unwrap_or_default();

    names.dedup();
    log::debug!("[devices] enumerated {} output devices", names.len());
    names
}
