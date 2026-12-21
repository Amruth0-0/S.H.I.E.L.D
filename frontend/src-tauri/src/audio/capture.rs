//! Audio capture: IPC commands that start and stop native capture.
//!
//! Audio threads emit `audio_chunk` events every 250 ms
//! (16 kHz, mono, 16-bit PCM, 8 000 bytes; matches backend/config/settings.py).
//! Other device formats are converted by `audio::dsp::FrameAssembler`.
//!
//! Events: `audio_chunk`, `capture_error` (capture stopped) and `capture_warning`
//! (running with a fallback). Start failures reject with `"<code>: <message>"`.
//!
//! The webview prefixes each frame with a little-endian uint32 `seq`. `seq` is the
//! chunk's `DelayBuffer` slot, assigned under the buffering lock and never rewound,
//! so a decision's chunk range always names the audio it was computed from.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, State};

use crate::audio::dsp::{i16_to_f32, FrameAssembler, OutputResampler};
use crate::audio::guidance;
#[cfg(target_os = "linux")]
use crate::audio::linux;
use crate::audio::routing::{pick_output_device, pick_system_audio_device, playback_would_loop};
use crate::config::DelayBufferConfig;
use crate::intercept::SubstitutionKind;
use crate::playback::{PlaybackConfig, PlaybackPipeline, PlaybackSink};

// ── Constants ────────────────────────────────────────────────────────────────

const TARGET_SAMPLE_RATE: u32 = 16_000;
/// Number of frames per 250 ms chunk at 16 kHz (mono, 16-bit → 2 bytes/frame).
const FRAMES_PER_CHUNK: usize = (TARGET_SAMPLE_RATE as usize) / 4; // 4 000 frames
const BYTES_PER_CHUNK:  usize = FRAMES_PER_CHUNK * 2;              // 8 000 bytes
/// Accepted range for `set_playback_config.delay_seconds`.
const MIN_DELAY_SECONDS: f64 = 0.25;
const MAX_DELAY_SECONDS: f64 = 10.0;

// ── Shared State ─────────────────────────────────────────────────────────────

enum RunningStream {
    Cpal { _stream: cpal::Stream },
    #[cfg(target_os = "linux")]
    Pulse { _stream: linux::PulseStream },
}

unsafe impl Send for RunningStream {}

enum CaptureDevice {
    Cpal(cpal::Device),
    #[cfg(target_os = "linux")]
    PulseMonitor,
}

/// Shared capture state injected via `app.manage()` in `main.rs`.
///
/// The playback pipeline lives for the whole app: it owns the shell `seq`
/// counter (its `DelayBuffer` write cursor), so keeping one instance is
/// what guarantees `seq` is never rewound.
pub struct CaptureState {
    stream: Mutex<Option<RunningStream>>,
    output_stream: Mutex<Option<RunningStream>>,
    playback: Arc<Mutex<PlaybackPipeline>>,
    sink: Arc<Mutex<PlaybackSink>>,
}

impl Default for CaptureState {
    fn default() -> Self {
        Self {
            stream: Mutex::new(None),
            output_stream: Mutex::new(None),
            playback: Arc::new(Mutex::new(PlaybackPipeline::new(
                DelayBufferConfig::default(),
                TARGET_SAMPLE_RATE,
                128,
            ))),
            sink: Arc::new(Mutex::new(PlaybackSink::default())),
        }
    }
}

// ── Payload Types ─────────────────────────────────────────────────────────────

/// Emitted every 250 ms while capture is active.
/// `data` is a `number[]` (JSON array of raw PCM bytes) because Tauri's
/// default serialiser does not support `Uint8Array`.  The frontend converts
/// it back with `new Uint8Array(chunk.data).buffer`.
#[derive(Serialize, Clone)]
pub struct AudioChunkPayload {
    data:      Vec<u8>,
    timestamp: String,  // Unix seconds (string, legacy)
    source:    String,  // "microphone" | "system_audio"
    /// 0-based shell slot index == DelayBuffer index (see Index Contract).
    seq:       u64,
    /// Unix time (seconds, ms precision) the chunk entered the delay buffer.
    capture_ts: f64,
}

/// Emitted as `capture_error` when a non-recoverable capture error occurs,
/// and as `capture_warning` for a non-fatal fallback.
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

fn emit_warning(app: &AppHandle, code: &str, message: &str) {
    log::warn!("[capture] {code}: {message}");
    let _ = app.emit("capture_warning", CaptureErrorPayload {
        code:    code.to_string(),
        message: message.to_string(),
    });
}

/// Logs a synchronous start failure and returns the command rejection.
fn reject(code: &str, message: String) -> String {
    log::error!("[capture] {code}: {message}");
    guidance::command_error(code, &message)
}

fn unix_now() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// Builds an input stream for sample type `T`, handing f32 samples to `on_samples`.
fn build_input<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mut on_samples: impl FnMut(&[f32]) + Send + 'static,
    err_app: AppHandle,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let mut scratch: Vec<f32> = Vec::new();
    let err_device = device.name().unwrap_or_else(|_| "unknown".to_string());
    device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            scratch.clear();
            scratch.extend(data.iter().map(|s| s.to_sample::<f32>()));
            on_samples(&scratch);
        },
        move |err| {
            log::error!("[capture] stream error: {err}");
            emit_error(
                &err_app,
                guidance::CAPTURE_FAILED,
                &guidance::capture_failed_message(&err_device, &err.to_string()),
            );
        },
        None,
    )
}

/// Builds an output stream for sample type `T` that plays the sink,
/// resampled to the device rate and duplicated to every channel.
fn build_output<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    sink: Arc<Mutex<PlaybackSink>>,
    on_error: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels.max(1) as usize;
    let mut resampler = OutputResampler::new(TARGET_SAMPLE_RATE, config.sample_rate.0);
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            let mut sink = sink.lock().unwrap();
            let mut pull = || i16_to_f32(sink.pop_sample());
            for frame in data.chunks_mut(channels) {
                let y = T::from_sample(resampler.next_sample(&mut pull));
                frame.fill(y);
            }
        },
        on_error,
        None,
    )
}

/// Prefers a native 16 kHz mono i16 config (no conversion); otherwise uses
/// the device default, whatever its rate / channels / sample format.
fn pick_input_config(device: &cpal::Device) -> Result<cpal::SupportedStreamConfig, String> {
    let native = device
        .supported_input_configs()
        .map_err(|e| e.to_string())?
        .find(|c| {
            c.channels() == 1
                && c.sample_format() == cpal::SampleFormat::I16
                && c.min_sample_rate().0 <= TARGET_SAMPLE_RATE
                && c.max_sample_rate().0 >= TARGET_SAMPLE_RATE
        })
        .map(|c| c.with_sample_rate(cpal::SampleRate(TARGET_SAMPLE_RATE)));
    match native {
        Some(c) => Ok(c),
        None => device.default_input_config().map_err(|e| e.to_string()),
    }
}

// ── IPC Commands ──────────────────────────────────────────────────────────────

/// Start native audio capture from `source` ("microphone" | "system_audio").
///
/// `output_device` names where intercepted audio is played (see
/// `get_output_devices`); `None` or blank = the default output. Choosing the
/// `shield_out` virtual sink lets a call app use its monitor as a microphone,
/// so the remote party hears the censored audio. An unknown name warns and
/// falls back where the default output can be used safely.
///
/// Capture runs on an audio thread. Device samples are converted to
/// 16 kHz mono i16, cut into 250 ms chunks, pushed through the playback
/// pipeline (which assigns each chunk its `seq`) and emitted to the webview
/// as `audio_chunk` events.
///
/// Failures before the stream runs reject the command with
/// `"<code>: <message>"` (`audio::guidance`); errors after that arrive as
/// `capture_error` events, non-fatal fallbacks as `capture_warning` events.
#[tauri::command]
pub async fn start_audio_capture(
    source:        String,
    output_device: Option<String>,
    app:           AppHandle,
    state:         State<'_, CaptureState>,
) -> Result<(), String> {
    log::info!("[capture] start_audio_capture source={source} output={output_device:?}");

    // Stop any existing capture first.
    state.stream.lock().unwrap().take();
    state.output_stream.lock().unwrap().take();

    let host = cpal::default_host();
    let os = std::env::consts::OS;

    let device = select_input_device(&host, &source, &app, os)?;
    let device_name = match &device {
        CaptureDevice::Cpal(device) => device.name().unwrap_or_else(|_| "unknown".to_string()),
        #[cfg(target_os = "linux")]
        CaptureDevice::PulseMonitor => linux::INPUT_MONITOR.to_string(),
    };
    log::debug!("[capture] using device: {device_name}");

    state.playback.lock().unwrap().flush();
    state.sink.lock().unwrap().reset();

    let output_ready = Arc::new(AtomicBool::new(false));
    let output_ready_cb = Arc::clone(&output_ready);
    let app_cb = app.clone();
    let source_cb = source.clone();
    let playback_cb = Arc::clone(&state.playback);
    let sink_cb = Arc::clone(&state.sink);

    let on_frame = move |bytes: Vec<u8>| {
        debug_assert_eq!(bytes.len(), BYTES_PER_CHUNK);
        let (seq, released) = {
            let mut playback = playback_cb.lock().unwrap();
            let seq = playback.write_cursor();
            (seq, playback.on_captured_frame(seq, bytes.clone()))
        };
        let now = unix_now();
        let _ = app_cb.emit(
            "audio_chunk",
            AudioChunkPayload {
                data: bytes,
                timestamp: format!("{}", now as u64),
                source: source_cb.clone(),
                seq,
                capture_ts: now,
            },
        );
        if let Some(processed) = released {
            let mut sink = sink_cb.lock().unwrap();
            if output_ready_cb.load(Ordering::Acquire) {
                sink.push_chunk(&processed);
            }
        }
    };

    let stream = match device {
        CaptureDevice::Cpal(device) => start_cpal_capture(&device, &device_name, on_frame, &app)?,
        #[cfg(target_os = "linux")]
        CaptureDevice::PulseMonitor => {
            let err_app = app.clone();
            let stream = linux::PulseStream::capture(on_frame, move |error| {
                emit_error(
                    &err_app,
                    guidance::CAPTURE_FAILED,
                    &guidance::capture_failed_message(linux::INPUT_MONITOR, &error.to_string()),
                );
            })
            .map_err(|error| reject(
                guidance::CAPTURE_FAILED,
                guidance::capture_failed_message(&device_name, &format!(
                    "{error}. Install parec from pulseaudio-utils (or the equivalent package)."
                )),
            ))?;
            RunningStream::Pulse { _stream: stream }
        }
    };
    *state.stream.lock().unwrap() = Some(stream);

    let output = start_playback(
        &host, &source, &device_name, output_device.as_deref(), &app,
        Arc::clone(&state.sink), output_ready,
    );
    *state.output_stream.lock().unwrap() = output;
    log::info!("[capture] capture started for source={source}");
    Ok(())
}

fn select_input_device(
    host: &cpal::Host,
    source: &str,
    app: &AppHandle,
    os: &str,
) -> Result<CaptureDevice, String> {
    #[cfg(target_os = "linux")]
    if source == "system_audio" {
        if linux::has_input_monitor() {
            return Ok(CaptureDevice::PulseMonitor);
        }
        return Err(reject(guidance::LOOPBACK_UNAVAILABLE, format!(
            "The {} source is missing or the audio server is unavailable. {}",
            linux::INPUT_MONITOR, guidance::virtual_device_setup(os),
        )));
    }

    let device = match source {
        "microphone" => {
            host.default_input_device().ok_or_else(|| {
                reject(guidance::DEVICE_NOT_FOUND, guidance::device_not_found_message(os))
            })?
        }
        "system_audio" => {
            let mut devices: Vec<cpal::Device> = host
                .input_devices()
                .map_err(|e| {
                    reject(guidance::LOOPBACK_UNAVAILABLE, format!(
                        "Could not list input devices ({e}). {}",
                        guidance::virtual_device_setup(os)
                    ))
                })?
                .collect();
            let names: Vec<String> = devices
                .iter()
                .map(|d| d.name().unwrap_or_default())
                .collect();
            match pick_system_audio_device(&names) {
                Some(i) => devices.swap_remove(i),
                None => {
                    let fallback = host.default_input_device().ok_or_else(|| {
                        reject(
                            guidance::LOOPBACK_UNAVAILABLE,
                            guidance::loopback_unavailable_message(os),
                        )
                    })?;
                    let name = fallback.name().unwrap_or_else(|_| "unknown".to_string());
                    emit_warning(
                        &app,
                        guidance::LOOPBACK_FALLBACK,
                        &guidance::loopback_fallback_message(os, &name),
                    );
                    fallback
                }
            }
        }
        _ => {
            return Err(reject(
                guidance::CAPTURE_FAILED,
                format!("Unknown audio source \"{source}\" (expected microphone or system_audio)."),
            ))
        }
    };

    Ok(CaptureDevice::Cpal(device))
}

fn start_cpal_capture(
    device: &cpal::Device,
    device_name: &str,
    mut on_frame: impl FnMut(Vec<u8>) + Send + 'static,
    app: &AppHandle,
) -> Result<RunningStream, String> {
    let supported = pick_input_config(device).map_err(|e| {
        reject(guidance::CAPTURE_FAILED, guidance::capture_failed_message(device_name, &e))
    })?;
    let sample_format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    log::info!(
        "[capture] stream config: {} Hz, {} ch, {:?} → 16 kHz mono i16",
        config.sample_rate.0, config.channels, sample_format
    );

    let mut assembler = FrameAssembler::new(
        config.sample_rate.0,
        config.channels,
        TARGET_SAMPLE_RATE,
        FRAMES_PER_CHUNK,
    );
    let on_samples = move |samples: &[f32]| {
        for frame in assembler.push(samples) {
            on_frame(frame.iter().flat_map(|sample| sample.to_le_bytes()).collect());
        }
    };

    let built = match sample_format {
        cpal::SampleFormat::I16 => build_input::<i16>(device, &config, on_samples, app.clone()),
        cpal::SampleFormat::U16 => build_input::<u16>(device, &config, on_samples, app.clone()),
        cpal::SampleFormat::I32 => build_input::<i32>(device, &config, on_samples, app.clone()),
        cpal::SampleFormat::F32 => build_input::<f32>(device, &config, on_samples, app.clone()),
        cpal::SampleFormat::F64 => build_input::<f64>(device, &config, on_samples, app.clone()),
        other => {
            return Err(reject(
                guidance::CAPTURE_FAILED,
                guidance::capture_failed_message(
                    device_name,
                    &format!("unsupported input sample format {other:?}"),
                ),
            ));
        }
    };
    let stream = built.map_err(|e| {
        reject(guidance::CAPTURE_FAILED, guidance::capture_failed_message(device_name, &e.to_string()))
    })?;

    stream.play().map_err(|e| {
        reject(guidance::CAPTURE_FAILED, guidance::capture_failed_message(device_name, &e.to_string()))
    })?;

    Ok(RunningStream::Cpal { _stream: stream })
}

fn start_playback(
    host: &cpal::Host,
    source: &str,
    capture_device: &str,
    requested: Option<&str>,
    app: &AppHandle,
    sink: Arc<Mutex<PlaybackSink>>,
    ready: Arc<AtomicBool>,
) -> Option<RunningStream> {
    let requested = requested.map(str::trim).filter(|name| !name.is_empty());
    #[cfg(target_os = "linux")]
    if requested == Some(linux::OUTPUT_SINK)
        || (source == "system_audio" && matches!(requested, None | Some("default" | "pipewire" | "pulse")))
    {
        let device = if requested == Some(linux::OUTPUT_SINK) {
            Some(linux::OUTPUT_SINK.to_string())
        } else {
            linux::default_sink()
        };
        let Some(device) = device else {
            emit_warning(app, guidance::NO_OUTPUT_DEVICE, &guidance::no_output_device_message());
            return None;
        };
        if device == linux::OUTPUT_SINK && !linux::has_output_sink() {
            emit_warning(app, guidance::NO_OUTPUT_DEVICE, &format!(
                "Output \"{device}\" was not found. {}",
                guidance::virtual_device_setup("linux"),
            ));
            return None;
        }
        if source == "system_audio" && crate::audio::routing::is_ingress_sink(&device) {
            emit_warning(app, guidance::PLAYBACK_LOOP_GUARD,
                &guidance::playback_loop_guard_message("linux", capture_device));
            return None;
        }
        let on_error = output_error_handler(app.clone(), device.clone(), Arc::clone(&sink), Arc::clone(&ready));
        ready.store(true, Ordering::Release);
        let callback = on_error.clone();
        return match linux::PulseStream::playback(&device, sink, move |error| callback(error.to_string())) {
            Ok(stream) => Some(RunningStream::Pulse { _stream: stream }),
            Err(error) => {
                on_error(format!("{error}. Verify that {device} exists and that pacat is installed."));
                None
            }
        };
    }

    let (device, is_default, missing) = select_output_device(host, requested);
    let os = std::env::consts::OS;
    if let Some(requested) = missing {
        // In Linux system capture the CPAL default has an unknown relation to
        // shield_in. The explicit Pulse default path is used on the next start.
        if source == "system_audio" && capture_device == "shield_in.monitor" {
            emit_warning(app, guidance::NO_OUTPUT_DEVICE,
                &format!("Output \"{requested}\" was not found. Choose another output or System Default."));
            return None;
        }
        emit_warning(app, guidance::OUTPUT_DEVICE_MISSING,
            &guidance::output_device_missing_message(os, &requested));
    }
    if playback_would_loop(source, capture_device, is_default)
        || (source == "system_audio" && is_default && capture_device == "shield_in.monitor")
        || (source == "system_audio" && requested.is_some_and(crate::audio::routing::is_ingress_sink))
    {
        emit_warning(app, guidance::PLAYBACK_LOOP_GUARD,
            &guidance::playback_loop_guard_message(os, capture_device));
        return None;
    }
    let Some(device) = device else {
        emit_warning(app, guidance::NO_OUTPUT_DEVICE, &guidance::no_output_device_message());
        return None;
    };
    let name = device.name().unwrap_or_else(|_| "unknown".to_string());
    let on_error = output_error_handler(app.clone(), name, Arc::clone(&sink), Arc::clone(&ready));
    ready.store(true, Ordering::Release);
    let callback = on_error.clone();
    match start_output(&device, sink, move |error| callback(error.to_string())) {
        Ok(stream) => Some(RunningStream::Cpal { _stream: stream }),
        Err(error) => {
            on_error(error);
            None
        }
    }
}

fn output_error_handler(
    app: AppHandle,
    device: String,
    sink: Arc<Mutex<PlaybackSink>>,
    ready: Arc<AtomicBool>,
) -> impl Fn(String) + Clone + Send + 'static {
    move |error| {
        if ready.swap(false, Ordering::AcqRel) {
            sink.lock().unwrap().reset();
            emit_warning(&app, guidance::NO_OUTPUT_DEVICE,
                &format!("Could not play censored audio through \"{device}\": {error}. Moderation still runs."));
        }
    }
}

/// The requested output device, else the default output. The flag is true
/// when the default output is used (the only one that can feed a monitor
/// back into capture, see `audio::routing`); the last item names a requested
/// device that was not found.
fn select_output_device(
    host: &cpal::Host,
    requested: Option<&str>,
) -> (Option<cpal::Device>, bool, Option<String>) {
    if let Some(name) = requested.filter(|n| !n.trim().is_empty()) {
        let mut devices: Vec<cpal::Device> = host
            .output_devices()
            .map(|d| d.collect())
            .unwrap_or_default();
        let names: Vec<String> = devices.iter().map(|d| d.name().unwrap_or_default()).collect();
        if let Some(i) = pick_output_device(&names, name) {
            let is_default = host
                .default_output_device()
                .and_then(|d| d.name().ok())
                .is_some_and(|d| d == names[i]);
            return (Some(devices.swap_remove(i)), is_default, None);
        }
        return (host.default_output_device(), true, Some(name.trim().to_string()));
    }
    (host.default_output_device(), true, None)
}

fn start_output(
    device: &cpal::Device,
    sink: Arc<Mutex<PlaybackSink>>,
    on_error: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<cpal::Stream, String> {
    let supported = device.default_output_config().map_err(|e| e.to_string())?;
    let format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let stream = match format {
        cpal::SampleFormat::I16 => build_output::<i16>(device, &config, sink, on_error),
        cpal::SampleFormat::U16 => build_output::<u16>(device, &config, sink, on_error),
        cpal::SampleFormat::I32 => build_output::<i32>(device, &config, sink, on_error),
        cpal::SampleFormat::F32 => build_output::<f32>(device, &config, sink, on_error),
        cpal::SampleFormat::F64 => build_output::<f64>(device, &config, sink, on_error),
        other => return Err(format!("unsupported output sample format {other:?}")),
    }
    .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(stream)
}

/// Stop audio capture and drop the cpal streams.
///
/// Held audio is discarded; the playback pipeline (and its seq counter)
/// is kept so decisions for already-sent chunks still resolve correctly.
#[tauri::command]
pub async fn stop_audio_capture(state: State<'_, CaptureState>) -> Result<(), String> {
    log::info!("[capture] stop_audio_capture");
    state.stream.lock().unwrap().take(); // cpal streams stop when dropped
    state.output_stream.lock().unwrap().take();
    state.playback.lock().unwrap().flush();
    state.sink.lock().unwrap().reset();
    Ok(())
}

/// Flush held audio, pending decisions and the playback sink.
///
/// Not needed for index alignment — `seq` is never rewound and the backend
/// takes chunk indices from the frame header, so a WebSocket reconnect
/// requires no shell-side reset. Kept as an explicit "drop what is held"
/// control; decisions for flushed slots resolve as `Late`.
#[tauri::command]
pub async fn reset_playback(state: State<'_, CaptureState>) -> Result<(), String> {
    state.playback.lock().unwrap().flush();
    state.sink.lock().unwrap().reset();
    log::info!("[capture] playback pipeline flushed");
    Ok(())
}

/// Apply the Settings page's delay-buffer preferences to the live pipeline.
///
/// - `delay_seconds`: delay window (0.25–10 s).
/// - `intercept_enabled`: false bypasses the buffer and ignores decisions.
/// - `substitution_mode`: "silence" | "beep" — what a `mask` decision
///   plays instead of the flagged chunk (`mute` is always silence).
///
/// Changing the effective delay flushes held audio (brief gap) so the new
/// delay starts cleanly.
#[tauri::command]
pub async fn set_playback_config(
    delay_seconds: f64,
    intercept_enabled: bool,
    substitution_mode: String,
    state: State<'_, CaptureState>,
) -> Result<(), String> {
    let config = parse_playback_config(delay_seconds, intercept_enabled, &substitution_mode)?;
    log::info!("[capture] set_playback_config {config:?}");
    if state.playback.lock().unwrap().set_config(config) {
        state.sink.lock().unwrap().reset();
    }
    Ok(())
}

fn parse_playback_config(
    delay_seconds: f64,
    intercept_enabled: bool,
    substitution_mode: &str,
) -> Result<PlaybackConfig, String> {
    if !(MIN_DELAY_SECONDS..=MAX_DELAY_SECONDS).contains(&delay_seconds) {
        return Err(format!(
            "delay_seconds must be within {MIN_DELAY_SECONDS}–{MAX_DELAY_SECONDS}, got {delay_seconds}"
        ));
    }
    let mask_substitution = match substitution_mode {
        "silence" => SubstitutionKind::Silence,
        "beep" => SubstitutionKind::Beep,
        other => return Err(format!("unknown substitution_mode '{other}'")),
    };
    Ok(PlaybackConfig { delay_seconds, intercept_enabled, mask_substitution })
}

/// Register a backend moderation decision against the live playback pipeline.
///
/// `chunk_index`..=`end_chunk_idx` is the inclusive range of shell `seq`s
/// the decision covers. `capture_timestamp` is the `capture_ts` of the
/// chunk at `chunk_index` (Unix seconds), so late-decision latency is real.
/// Returns `"idx:Outcome"` pairs for logging.
#[tauri::command]
pub async fn register_moderation_decision(
    chunk_index: u64,
    end_chunk_idx: u64,
    action: String,
    decision_timestamp: f64,
    capture_timestamp: f64,
    state: State<'_, CaptureState>,
) -> Result<String, String> {
    let outcomes = state.playback.lock().unwrap().register_range(
        chunk_index,
        end_chunk_idx,
        &action,
        decision_timestamp,
        capture_timestamp,
    );
    Ok(outcomes
        .iter()
        .map(|(idx, outcome)| format!("{idx}:{outcome:?}"))
        .collect::<Vec<_>>()
        .join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_config_validation() {
        let c = parse_playback_config(2.0, true, "silence").unwrap();
        assert_eq!(c.mask_substitution, SubstitutionKind::Silence);
        assert!(parse_playback_config(0.1, true, "beep").is_err());
        assert!(parse_playback_config(2.0, true, "loud").is_err());
    }
}
