//! Tests for the user-facing audio-device messages (src/audio/guidance.rs).

#[path = "../src/audio/guidance.rs"]
pub mod guidance;

use guidance::*;

#[test]
fn virtual_device_setup_names_the_right_tool_per_os() {
    assert!(virtual_device_setup("linux").contains("scripts/setup_virtual_sink.sh up"));
    assert!(virtual_device_setup("windows").contains("VB-Cable"));
    assert!(virtual_device_setup("windows").contains("https://vb-audio.com/Cable/"));
    assert!(virtual_device_setup("macos").contains("BlackHole"));
    assert!(virtual_device_setup("macos").contains("https://existential.audio/blackhole/"));
    // Unknown OS still tells the user what to do.
    assert!(virtual_device_setup("freebsd").contains("virtual audio cable"));
}

#[test]
fn loopback_messages_point_to_virtual_device_setup() {
    for os in ["linux", "windows", "macos"] {
        let unavailable = loopback_unavailable_message(os);
        assert!(unavailable.contains(virtual_device_setup(os)), "{os}: {unavailable}");
    }
    let mac = loopback_fallback_message("macos", "MacBook Pro Microphone");
    assert!(mac.contains("\"MacBook Pro Microphone\""));
    assert!(mac.contains("BlackHole"));
    let win = loopback_fallback_message("windows", "Microphone (Realtek)");
    assert!(win.contains("VB-Cable"));
}

#[test]
fn linux_loopback_guidance_names_exact_ingress_and_dependencies() {
    let message = virtual_device_setup("linux");
    assert!(message.contains("setup_virtual_sink.sh up"));
    assert!(message.contains("pulseaudio-utils"));
    assert!(message.contains("SHIELD_in for System Audio capture"));
}

#[test]
fn output_and_loop_messages_name_the_device() {
    let missing = output_device_missing_message("windows", "CABLE Input (VB-Audio Virtual Cable)");
    assert!(missing.contains("\"CABLE Input (VB-Audio Virtual Cable)\""));
    assert!(missing.contains("VB-Cable"));
    let looped = playback_loop_guard_message("linux", "Monitor of Built-in Audio");
    assert!(looped.contains("Monitor of Built-in Audio"));
    assert!(looped.contains("Moderation still runs"));
}

#[test]
fn device_not_found_is_os_specific() {
    assert!(device_not_found_message("macos").contains("System Settings"));
    assert!(device_not_found_message("windows").contains("Settings → System → Sound"));
    assert!(device_not_found_message("linux").contains("pactl"));
}

#[test]
fn command_error_is_code_colon_message() {
    let raw = command_error(DEVICE_NOT_FOUND, &device_not_found_message("linux"));
    let (code, message) = raw.split_once(": ").unwrap();
    assert_eq!(code, "device_not_found");
    assert!(message.starts_with("No microphone was found."));
}
