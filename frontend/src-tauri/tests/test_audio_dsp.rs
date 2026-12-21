//! Tests for capture format conversion and system-audio routing guards.

#[path = "../src/audio/dsp.rs"]
pub mod dsp;
#[path = "../src/audio/routing.rs"]
pub mod routing;

use dsp::{FrameAssembler, OutputResampler};
use routing::{feedback_loop_risk, pick_system_audio_device};

const FRAME: usize = 4000; // 250 ms @ 16 kHz

#[test]
fn native_16k_mono_passes_through_frame_aligned() {
    let mut fa = FrameAssembler::new(16_000, 1, 16_000, FRAME);
    let input: Vec<f32> = (0..16_000).map(|i| ((i % 100) as f32 / 100.0) - 0.5).collect();
    let frames = fa.push(&input);
    // 1 s of audio → 4 frames of 250 ms (one-sample interpolation lag aside).
    assert_eq!(frames.len(), 4);
    assert!(frames.iter().all(|f| f.len() == FRAME));
}

#[test]
fn stereo_48k_is_downmixed_and_resampled_to_250ms_frames() {
    let mut fa = FrameAssembler::new(48_000, 2, 16_000, FRAME);
    // 1 s of 48 kHz stereo, fed in uneven callback sizes.
    let mut frames = Vec::new();
    let stereo: Vec<f32> = (0..48_000).flat_map(|_| [0.5_f32, -0.5_f32]).collect();
    for piece in stereo.chunks(2 * 441) {
        frames.extend(fa.push(piece));
    }
    assert_eq!(frames.len(), 4, "1 s @ 48 kHz must give 4 × 250 ms frames");
    // L=+0.5, R=-0.5 downmix to silence.
    assert!(frames.iter().flatten().all(|s| s.abs() <= 1));
}

#[test]
fn resampled_rate_matches_wall_clock() {
    // 44.1 kHz mono DC: 10 s of input must give 40 frames (± 1).
    let mut fa = FrameAssembler::new(44_100, 1, 16_000, FRAME);
    let mut n = 0;
    for _ in 0..100 {
        n += fa.push(&vec![0.25_f32; 4_410]).len();
    }
    assert!((39..=40).contains(&n), "got {n} frames");
}

#[test]
fn output_resampler_upsamples_16k_to_48k() {
    let mut r = OutputResampler::new(16_000, 48_000);
    let mut pulled = 0;
    let mut pull = || {
        pulled += 1;
        0.5
    };
    let out: Vec<f32> = (0..48_000).map(|_| r.next_sample(&mut pull)).collect();
    assert!((15_999..=16_001).contains(&pulled), "pulled {pulled}");
    assert!((out[100] - 0.5).abs() < 1e-6);
}

#[test]
fn system_audio_prefers_shield_null_sink_monitor() {
    let names: Vec<String> = [
        "Built-in Mic",
        "Monitor of Built-in Speakers",
        "Monitor of shield_in",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert_eq!(pick_system_audio_device(&names), Some(2));
    assert_eq!(pick_system_audio_device(&names[..2]), Some(1));
    assert_eq!(pick_system_audio_device(&names[..1]), None);
}

#[test]
fn feedback_guard_blocks_default_output_monitor_only() {
    assert!(feedback_loop_risk("system_audio", "Monitor of Built-in Speakers"));
    assert!(!feedback_loop_risk("system_audio", "Monitor of shield_in"));
    assert!(!feedback_loop_risk("microphone", "Built-in Mic"));
    assert!(!feedback_loop_risk("system_audio", "Built-in Mic"));
}

#[test]
fn explicit_non_default_output_cannot_loop() {
    use routing::playback_would_loop;
    // Default output + a regular monitor = loop; a chosen non-default output does not.
    assert!(playback_would_loop("system_audio", "Monitor of Built-in Speakers", true));
    assert!(!playback_would_loop("system_audio", "Monitor of Built-in Speakers", false));
    // With a dedicated ingress, an unrelated default output is normally safe.
    assert!(!playback_would_loop("system_audio", "Monitor of shield_in", true));
    assert!(!playback_would_loop("microphone", "Built-in Mic", true));
}

#[test]
fn output_device_is_picked_by_exact_name() {
    use routing::pick_output_device;
    let names: Vec<String> = ["Built-in Speakers", "shield_out", "HDMI"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(pick_output_device(&names, "shield_out"), Some(1));
    assert_eq!(pick_output_device(&names, "  shield_out "), Some(1));
    assert_eq!(pick_output_device(&names, "shield"), None); // no partial matches
    assert_eq!(pick_output_device(&names, ""), None);
}

#[test]
fn system_audio_does_not_recapture_the_egress_monitor() {
    let names = [
        "Monitor of SHIELD_out",
        "shield_internal.monitor",
        "Monitor of SHIELD_in",
    ]
    .map(String::from);
    assert_eq!(pick_system_audio_device(&names), Some(2));
    assert_eq!(pick_system_audio_device(&names[..2]), Some(1));
    assert_eq!(pick_system_audio_device(&names[..1]), None);
    assert!(feedback_loop_risk("system_audio", "Monitor of SHIELD_out"));
    assert!(routing::is_ingress_sink("SHIELD_in"));
    assert!(!routing::is_ingress_sink("shield_out"));
}
