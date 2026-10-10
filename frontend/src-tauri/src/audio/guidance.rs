//! User-facing audio-device error and warning messages.
//!
//! Every message says what went wrong and what to do next, including how to
//! set up the virtual audio device for the platform:
//!
//! | OS      | Virtual device                    | Setup                               |
//! |---------|-----------------------------------|-------------------------------------|
//! | Linux   | `shield_in` / `shield_out` sinks  | `scripts/setup_virtual_sink.sh up`  |
//! | Windows | VB-Cable                          | <https://vb-audio.com/Cable/>       |
//! | macOS   | BlackHole 2ch                     | <https://existential.audio/blackhole/> |
//!
//! Functions take the OS name (`std::env::consts::OS`: "linux", "windows",
//! "macos", …) so every platform's text is unit-testable on any host.
//!
//! Synchronous `start_audio_capture` failures reject the command with
//! `command_error(code, message)` = `"<code>: <message>"`; the frontend
//! (`services/audioDeviceGuidance.ts`) splits it back into a
//! `NativeAudioError`. Non-fatal fallbacks are emitted as `capture_warning`
//! events with the same `{ code, message }` shape.

#![allow(dead_code)]

/// `capture_error` / command-rejection codes (frontend `NativeAudioErrorCode`).
pub const DEVICE_NOT_FOUND: &str = "device_not_found";
pub const LOOPBACK_UNAVAILABLE: &str = "loopback_unavailable";
pub const CAPTURE_FAILED: &str = "capture_failed";

/// `capture_warning` codes (frontend `NativeAudioWarningCode`).
pub const LOOPBACK_FALLBACK: &str = "loopback_fallback";
pub const OUTPUT_DEVICE_MISSING: &str = "output_device_missing";
pub const PLAYBACK_LOOP_GUARD: &str = "playback_loop_guard";
pub const NO_OUTPUT_DEVICE: &str = "no_output_device";

/// How to install / create the virtual audio device on `os`.
pub fn virtual_device_setup(os: &str) -> &'static str {
    match os {
        "linux" => {
            "Run `scripts/setup_virtual_sink.sh up` to create the shield_in / shield_out \
             virtual devices, start capture, then run `scripts/setup_virtual_sink.sh listen` \
             (censor what you hear) or `scripts/setup_virtual_sink.sh speak` (censor your \
             voice) to route S.H.I.E.L.D.'s streams."
        }
        "windows" => {
            "Install VB-Cable (https://vb-audio.com/Cable/), restart S.H.I.E.L.D., choose \
             \"CABLE Input\" in Settings → Intercepted Audio Output and select \"CABLE Output\" \
             as the microphone in your call app."
        }
        "macos" => {
            "Install BlackHole 2ch (https://existential.audio/blackhole/), restart S.H.I.E.L.D., \
             choose \"BlackHole 2ch\" in Settings → Intercepted Audio Output and select it as \
             the microphone in your call app."
        }
        _ => "Install a virtual audio cable for your OS and select it in Settings → Intercepted Audio Output.",
    }
}

/// No default input device (no microphone, or the OS hides it from the app).
pub fn device_not_found_message(os: &str) -> String {
    let check = match os {
        "macos" => "Plug in a microphone and check System Settings → Sound → Input.",
        "windows" => "Plug in a microphone and check Settings → System → Sound → Input.",
        "linux" => "Plug in a microphone and check that PipeWire/PulseAudio lists an input (`pactl list short sources`).",
        _ => "Plug in a microphone and check your OS sound settings.",
    };
    format!("No microphone was found. {check}")
}

/// `system_audio` requested but there is no input at all to fall back to.
pub fn loopback_unavailable_message(os: &str) -> String {
    format!(
        "System audio capture needs a virtual audio device, and no input device was found. {}",
        virtual_device_setup(os)
    )
}

/// `system_audio` requested, no monitor/loopback input found: capture runs
/// on the default input instead.
pub fn loopback_fallback_message(os: &str, device: &str) -> String {
    if os == "linux" {
        // cpal's ALSA host never lists PipeWire monitors, so this is the
        // normal Linux path: the script moves the capture stream.
        format!(
            "Capturing \"{device}\" (the default input). To capture system audio instead, run \
             `scripts/setup_virtual_sink.sh up`, then `scripts/setup_virtual_sink.sh listen` \
             while capture is running."
        )
    } else {
        format!(
            "No system-audio (loopback) device found, so S.H.I.E.L.D. is capturing \"{device}\" \
             (your default input) instead. {}",
            virtual_device_setup(os)
        )
    }
}

/// The output device chosen in Settings is not present.
pub fn output_device_missing_message(os: &str, requested: &str) -> String {
    format!(
        "Intercepted Audio Output \"{requested}\" was not found, so censored audio plays on the \
         default output. Reconnect the device or pick another one in Settings. {}",
        virtual_device_setup(os)
    )
}

/// Playback to the default output would echo into the captured monitor.
pub fn playback_loop_guard_message(os: &str, device: &str) -> String {
    format!(
        "Local playback is off: \"{device}\" monitors your default output, so playing censored \
         audio there would echo. Moderation still runs. To hear censored audio, capture the \
         shield_in monitor or choose a different Intercepted Audio Output. {}",
        virtual_device_setup(os)
    )
}

/// No output device at all (headless machine).
pub fn no_output_device_message() -> String {
    "No audio output device was found, so censored audio is not played. Moderation still runs."
        .to_string()
}

/// A capture stream could not be opened or failed while running.
pub fn capture_failed_message(device: &str, detail: &str) -> String {
    format!(
        "Could not capture audio from \"{device}\": {detail}. Close other apps that use the \
         device exclusively, reconnect it, or choose another source, then press Start again."
    )
}

/// Command rejection string: `"<code>: <message>"`.
pub fn command_error(code: &str, message: &str) -> String {
    format!("{code}: {message}")
}
