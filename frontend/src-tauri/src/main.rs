//! S.H.I.E.L.D. Native Shell — Tauri v2 entry point.
//!
//! Responsibilities (this crate):
//!   • Register IPC commands that the React frontend calls.
//!   • Own the audio capture lifecycle (mic + system-audio loopback via cpal).
//!   • Emit `audio_chunk` and `capture_error` events to the webview.
//!
//! This crate does NOT perform ML inference, make backend API calls, or
//! contain business logic — it captures audio and forwards it unchanged.

// Prevent a console window opening on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod permissions;
mod config;
mod delay_buffer;
mod intercept;
mod decision_sync;
mod playback;

use tauri::Manager;

fn main() {
    // Initialise env_logger so `log::` macros work in dev mode.
    env_logger::init();

    tauri::Builder::default()
        // ── IPC Commands ──────────────────────────────────────────────────
        .invoke_handler(tauri::generate_handler![
            // Audio capture lifecycle
            audio::capture::start_audio_capture,
            audio::capture::stop_audio_capture,
            // Decision feedback from the webview into the delay/intercept pipeline
            audio::capture::register_moderation_decision,
            // Reset delay/decision pipeline on a new backend session
            audio::capture::reset_playback,
            // Settings page → delay / intercept / substitution preferences
            audio::capture::set_playback_config,
            // Device enumeration
            audio::devices::get_audio_devices,
            audio::devices::get_output_devices,
            // OS-level permission request
            permissions::request_audio_permission,
        ])
        // ── App-level setup ───────────────────────────────────────────────
        .setup(|app| {
            // Store a handle to the audio capture state so commands can
            // share it safely across async boundaries.
            app.manage(audio::capture::CaptureState::default());
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("S.H.I.E.L.D. native shell failed to start");
}
