//! Audio capture — IPC commands for starting and stopping native audio capture.
//!
//! # Design
//! Audio capture runs on a dedicated OS thread (spawned by `cpal`).  
//! The capture thread emits `audio_chunk` Tauri events to the webview at a
//! 250 ms cadence so the frontend can stream binary PCM frames to the
//! FastAPI WebSocket without changing the backend protocol.
//!
//! # Chunk Contract (matches backend/app/config.py)
//! | Property      | Value                  |
//! |---------------|------------------------|
//! | Sample rate   | 16 000 Hz              |
//! | Channels      | 1 (mono, downmixed)    |
//! | Bit depth     | 16-bit PCM signed      |
//! | Chunk window  | 250 ms                 |
//! | Chunk bytes   | 16 000 * 0.25 * 2 = 8 000 |
//!
//! # IPC Events emitted
//! - `audio_chunk`   → `AudioChunkPayload`
//! - `capture_error` → `CaptureErrorPayload`
//!
//! # Binary Frame Contract (native shell → backend)
//! Each binary PCM frame sent over the webview WebSocket is prefixed with a
//! little-endian uint32 sequence number (`seq`) identifying the 250 ms shell
//! chunk — the webview packs it in before forwarding to the backend.
//!
//!   | uint32 seq LE (4 B) | 16 kHz i16 mono PCM payload |

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::Serialize;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, State};

use crate::config::DelayBufferConfig;
use crate::decision_sync::ModerationDecisionEvent;
use crate::playback::{PlaybackPipeline, PlaybackSink};

// ── Constants ────────────────────────────────────────────────────────────────

const TARGET_SAMPLE_RATE: u32 = 16_000;
/// Number of frames per 250 ms chunk at 16 kHz (mono, 16-bit → 2 bytes/frame).
const FRAMES_PER_CHUNK: usize = (TARGET_SAMPLE_RATE as usize) / 4; // 4 000 frames
const BYTES_PER_CHUNK:  usize = FRAMES_PER_CHUNK * 2;              // 8 000 bytes

// ── Shared State ─────────────────────────────────────────────────────────────

#[allow(dead_code)]
pub struct SendStream(pub cpal::Stream);
unsafe impl Send for SendStream {}
unsafe impl Sync for SendStream {}

/// Shared capture state injected via `app.manage()` in `main.rs`.
/// Holds the active cpal Stream (if any) so `stop_audio_capture` can drop it.
#[derive(Default)]
pub struct CaptureState {
    stream: Mutex<Option<SendStream>>,
    output_stream: Mutex<Option<SendStream>>,
    playback: Mutex<Option<Arc<Mutex<PlaybackPipeline>>>>,
    sink: Arc<Mutex<PlaybackSink>>,
}

// ── Payload Types ─────────────────────────────────────────────────────────────

/// Emitted every 250 ms while capture is active.
/// `data` is a `number[]` (JSON array of raw PCM bytes) because Tauri's
/// default serialiser does not support `Uint8Array`.  The frontend converts
/// it back with `new Uint8Array(chunk.data).buffer`.
#[derive(Serialize, Clone)]
pub struct AudioChunkPayload {
    data:      Vec<u8>,
    timestamp: String,  // ISO 8601
    source:    String,  // "microphone" | "system_audio"
    /// Monotonic 1-based shell chunk index (250 ms frame counter).
    seq:       u64,
}

/// Emitted when a non-recoverable capture error occurs.
#[derive(Serialize, Clone)]
pub struct CaptureErrorPayload {
    code:    String,  // NativeAudioErrorCode matching frontend types
    message: String,
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn emit_error(app: &AppHandle, code: &str, message: &str) {
    let _ = app.emit("capture_error", CaptureErrorPayload {
        code:    code.to_string(),
        message: message.to_string(),
    });
}

fn now_iso() -> String {
    // Use a simple RFC-3339 timestamp without pulling in the chrono crate.
    // std::time gives us a SystemTime; format it manually.
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // Minimal ISO 8601 — good enough for logging; replace with chrono if precise
    // sub-second resolution matters.
    format!("{secs}")
}

// ── IPC Commands ──────────────────────────────────────────────────────────────

/// Start native audio capture from `source` ("microphone" | "system_audio").
///
/// Capture runs on a cpal-managed OS thread.  The captured PCM is accumulated
/// in an internal ring buffer and emitted to the webview as `audio_chunk`
/// events every 250 ms.
///
/// Errors are surfaced via `capture_error` events rather than command return
/// values so the frontend does not need to await-then-handle on the same call.
#[tauri::command]
pub async fn start_audio_capture(
    source:    String,
    app:       AppHandle,
    state:     State<'_, CaptureState>,
) -> Result<(), String> {
    log::info!("[capture] start_audio_capture source={source}");

    // Stop any existing capture first.
    {
        let mut guard = state.stream.lock().unwrap();
        if let Some(s) = guard.take() {
            drop(s);
        }
    }

    let host = cpal::default_host();

    // Select device based on source type.
    let device = match source.as_str() {
        "microphone" => {
            host.default_input_device()
                .ok_or_else(|| "device_not_found".to_string())?
        }
        "system_audio" => {
            // On Linux (PulseAudio/PipeWire) the monitor source appears as an
            // input device with " monitor" suffix.  On Windows WASAPI loopback
            // uses a separate host; on macOS a virtual driver is required.
            // For now: attempt to find a loopback/monitor device; fall back to
            // default input with a warning.
            host.input_devices()
                .map_err(|e| e.to_string())?
                .find(|d| {
                    d.name()
                        .map(|n| n.to_lowercase().contains("monitor"))
                        .unwrap_or(false)
                })
                .or_else(|| host.default_input_device())
                .ok_or_else(|| "loopback_unavailable".to_string())?
        }
        _ => return Err(format!("Unknown source: {source}")),
    };

    log::debug!(
        "[capture] using device: {}",
        device.name().unwrap_or_else(|_| "unknown".to_string())
    );

    // Prefer 16 kHz mono; fall back to whatever the device supports.
    let config = device
        .supported_input_configs()
        .map_err(|e| e.to_string())?
        .find(|c| {
            c.channels() == 1
                && c.min_sample_rate().0 <= TARGET_SAMPLE_RATE
                && c.max_sample_rate().0 >= TARGET_SAMPLE_RATE
        })
        .map(|c| c.with_sample_rate(cpal::SampleRate(TARGET_SAMPLE_RATE)).into())
        .unwrap_or_else(|| {
            device
                .default_input_config()
                .expect("no default input config")
                .into()
        });

    log::debug!("[capture] stream config: {config:?}");

    // Ring buffer accumulates frames until a full 250 ms chunk is ready.
    let ring:    Arc<Mutex<Vec<i16>>> = Arc::new(Mutex::new(Vec::with_capacity(FRAMES_PER_CHUNK * 2)));
    let ring_cb  = Arc::clone(&ring);
    let app_cb   = app.clone();
    let source_cb = source.clone();

    // Playback pipeline: DelayBuffer → DecisionSync → Interceptor.
    let playback = Arc::new(Mutex::new(PlaybackPipeline::new(
        DelayBufferConfig::default(),
        TARGET_SAMPLE_RATE,
        128,
    )));
    let playback_cb = Arc::clone(&playback);
    let sink_cb = Arc::clone(&state.sink);
    {
        let mut guard = state.playback.lock().unwrap();
        *guard = Some(Arc::clone(&playback));
    }

    let err_app = app.clone();
    // Shell-side 250 ms frame counter — included in every `audio_chunk`
    // payload so the webview can embed it in the binary WS frames.
    let mut chunk_seq: u64 = 0;
    let stream = device
        .build_input_stream(
            &config,
            // ── Data callback ── runs on cpal's audio thread ──────────────
            move |data: &[i16], _: &cpal::InputCallbackInfo| {
                let mut buf = ring_cb.lock().unwrap();
                buf.extend_from_slice(data);

                while buf.len() >= FRAMES_PER_CHUNK {
                    // Extract one chunk's worth of frames.
                    let chunk_frames: Vec<i16> = buf.drain(..FRAMES_PER_CHUNK).collect();

                    // Convert i16 samples → raw bytes (little-endian).
                    let bytes: Vec<u8> = chunk_frames
                        .iter()
                        .flat_map(|s| s.to_le_bytes())
                        .collect();

                    debug_assert_eq!(bytes.len(), BYTES_PER_CHUNK);
                    chunk_seq += 1;

                    let _ = app_cb.emit(
                        "audio_chunk",
                        AudioChunkPayload {
                            data:      bytes.clone(),
                            timestamp: now_iso(),
                            source:    source_cb.clone(),
                            seq:       chunk_seq,
                        },
                    );

                    // Wire the release path: push through the DelayBuffer;
                    // DecisionSync + Interceptor may substitute the chunk
                    // before it reaches the playback sink.
                    if let Ok(mut playback) = playback_cb.lock() {
                        if let Some(processed) = playback.on_captured_chunk(bytes) {
                            sink_cb.lock().unwrap().push_chunk(&processed);
                        }
                    }
                }
            },
            // ── Error callback ─────────────────────────────────────────────
            move |err| {
                log::error!("[capture] stream error: {err}");
                emit_error(&err_app, "capture_failed", &err.to_string());
            },
            None, // latency hint — use cpal default
        )
        .map_err(|e| {
            emit_error(&app, "capture_failed", &e.to_string());
            e.to_string()
        })?;

    stream.play().map_err(|e| {
        emit_error(&app, "capture_failed", &e.to_string());
        e.to_string()
    })?;

    // Store the input stream so it stays alive (drop = stop).
    let mut guard = state.stream.lock().unwrap();
    *guard = Some(SendStream(stream));

    // ── Output stream: plays back delay-buffered, intercepted audio ───────────
    // Non-fatal if no output device exists (headless); capture still works.
    if let Some(out_device) = host.default_output_device() {
        let out_config = out_device
            .supported_output_configs()
            .map_err(|e| e.to_string())?
            .find(|c| {
                c.channels() == 1
                    && c.min_sample_rate().0 <= TARGET_SAMPLE_RATE
                    && c.max_sample_rate().0 >= TARGET_SAMPLE_RATE
            })
            .map(|c| c.with_sample_rate(cpal::SampleRate(TARGET_SAMPLE_RATE)).into())
            .unwrap_or_else(|| {
                out_device
                    .default_output_config()
                    .expect("no default output config")
                    .into()
            });
        let sink_out = Arc::clone(&state.sink);
        match out_device.build_output_stream(
            &out_config,
            move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                let mut sink = sink_out.lock().unwrap();
                let drained = sink.drain(data.len());
                for (dst, src) in data.iter_mut().zip(drained.iter()) {
                    *dst = *src;
                }
            },
            move |err| {
                log::error!("[capture] output stream error: {err}");
            },
            None,
        ) {
            Ok(out_stream) => {
                if let Err(e) = out_stream.play() {
                    log::warn!("[capture] could not start output stream: {e}");
                } else {
                    let mut out_guard = state.output_stream.lock().unwrap();
                    *out_guard = Some(SendStream(out_stream));
                }
            }
            Err(e) => log::warn!("[capture] output stream unavailable: {e}"),
        }
    } else {
        log::warn!("[capture] no default output device — playback disabled");
    }

    log::info!("[capture] capture started for source={source}");
    Ok(())
}

/// Stop audio capture and drop the cpal stream.
#[tauri::command]
pub async fn stop_audio_capture(state: State<'_, CaptureState>) -> Result<(), String> {
    log::info!("[capture] stop_audio_capture");
    let mut guard = state.stream.lock().unwrap();
    if let Some(s) = guard.take() {
        drop(s); // cpal streams stop when dropped
    }
    let mut out_guard = state.output_stream.lock().unwrap();
    if let Some(s) = out_guard.take() {
        drop(s);
    }
    let mut pb = state.playback.lock().unwrap();
    *pb = None;
    Ok(())
}

/// Reset the delay-buffer / decision-sync pipeline and the playback sink.
///
/// The backend resets its per-connection `AudioChunker` (and its
/// 250 ms/500 ms index space) on every new WebSocket session. The shell
/// side must do the equivalent reset, otherwise the shell's 250 ms
/// `write_cursor` drifts from the backend's indices and every moderation
/// decision would apply to the wrong chunk. Called by the webview when it
/// receives `connection_established` from `/ws/audio/{session_id}`.
#[tauri::command]
pub async fn reset_playback(state: State<'_, CaptureState>) -> Result<(), String> {
    {
        let guard = state.playback.lock().unwrap();
        if let Some(playback) = guard.as_ref() {
            let mut pb = playback.lock().unwrap();
            pb.reset();
        }
    }
    state.sink.lock().unwrap().reset();
    log::info!("[capture] playback pipeline reset (new backend session)");
    Ok(())
}

/// Register a backend moderation decision against the live playback pipeline.
///
/// The React layer forwards `action` values from the WebSocket decision feed
/// here; the playback pipeline substitutes (or passes through) the affected
/// buffered chunk before playback.
#[tauri::command]
pub async fn register_moderation_decision(
    chunk_index: u64,
    end_chunk_idx: u64,
    action: String,
    decision_timestamp: f64,
    capture_timestamp: f64,
    state: State<'_, CaptureState>,
) -> Result<String, String> {
    let playback_guard = state.playback.lock().unwrap();
    let playback = playback_guard
        .as_ref()
        .ok_or_else(|| "playback_not_started".to_string())?;
    let mut pb = playback.lock().unwrap();
    let read_cursor = pb.read_cursor();
    let start = chunk_index.min(end_chunk_idx);
    let end = chunk_index.max(end_chunk_idx);
    let mut outcomes = Vec::new();
    for idx in start..=end {
        let outcome = pb.register_decision(
            ModerationDecisionEvent {
                chunk_index: idx,
                action: action.clone(),
                decision_timestamp,
                capture_timestamp,
            },
            read_cursor,
        );
        outcomes.push(format!("{idx}:{outcome:?}"));
    }
    Ok(outcomes.join(", "))
}
