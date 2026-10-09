//! Capture-device selection and the monitor → output feedback-loop guard.
//!
//! `system_audio` capture on Linux uses a PulseAudio/PipeWire *monitor*
//! source. If that monitor belongs to the default output device, playing the
//! delayed audio back to the default output feeds it straight into the
//! monitor again: an endless echo every `delay_seconds`. Safe routing is a
//! dedicated null sink the source app plays into, whose monitor we capture,
//! with our playback going to the real output:
//!
//! ```text
//! pactl load-module module-null-sink sink_name=shield_in
//! # route the app to "shield_in"; S.H.I.E.L.D. captures "Monitor of shield_in"
//! ```
//!
//! Any other monitor is assumed to be the default output's, so playback to
//! the default output is disabled for that session (capture + moderation
//! still run). Playback to an explicitly chosen output device that is not the
//! default (e.g. the `shield_out` sink, whose monitor a call app uses as its
//! microphone) cannot loop back and is allowed.
//!
//! `scripts/setup_virtual_sink.sh` creates these devices.

#![allow(dead_code)]

/// Name fragment identifying the dedicated null sink (see module docs).
pub const SHIELD_SINK_HINT: &str = "shield";

fn is_monitor(name: &str) -> bool {
    name.to_lowercase().contains("monitor")
}

/// Picks the capture device for `system_audio` from the input device names:
/// the S.H.I.E.L.D. null-sink monitor if present, else any monitor.
pub fn pick_system_audio_device(names: &[String]) -> Option<usize> {
    names
        .iter()
        .position(|n| is_monitor(n) && n.to_lowercase().contains(SHIELD_SINK_HINT))
        .or_else(|| names.iter().position(|n| is_monitor(n)))
}

/// True when playing back to the default output would loop into the
/// capture device (see module docs).
pub fn feedback_loop_risk(source: &str, capture_device: &str) -> bool {
    source == "system_audio"
        && is_monitor(capture_device)
        && !capture_device.to_lowercase().contains(SHIELD_SINK_HINT)
}

/// True when playback would loop into the capture device: only playback to
/// the default output can feed a non-S.H.I.E.L.D. monitor (see module docs).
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
