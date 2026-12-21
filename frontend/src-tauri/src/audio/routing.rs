//! Capture-device selection and the monitor → output feedback-loop guard.

#![allow(dead_code)]

fn is_monitor(name: &str) -> bool {
    name.to_ascii_lowercase().contains("monitor")
}

pub fn is_ingress_sink(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case("shield_in")
}

fn is_monitor_of(name: &str, sink: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    name == format!("{sink}.monitor") || name == format!("monitor of {sink}")
}

/// Prefer the dedicated ingress monitor. The outgoing monitor carries audio
/// that has already been moderated and is never a system-capture fallback.
pub fn pick_system_audio_device(names: &[String]) -> Option<usize> {
    names
        .iter()
        .position(|name| is_monitor_of(name, "shield_in"))
        .or_else(|| names.iter().position(|name| {
            is_monitor(name) && !is_monitor_of(name, "shield_out")
        }))
}

pub fn feedback_loop_risk(source: &str, capture_device: &str) -> bool {
    source == "system_audio"
        && is_monitor(capture_device)
        && !is_monitor_of(capture_device, "shield_in")
}

pub fn playback_would_loop(source: &str, capture_device: &str, output_is_default: bool) -> bool {
    output_is_default && feedback_loop_risk(source, capture_device)
}

/// Index of the output device named exactly `requested` (blank = none).
pub fn pick_output_device(names: &[String], requested: &str) -> Option<usize> {
    let requested = requested.trim();
    if requested.is_empty() {
        return None;
    }
    names.iter().position(|n| n == requested)
}
