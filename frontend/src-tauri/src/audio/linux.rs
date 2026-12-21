//! Raw 16 kHz PCM streams bound to named PulseAudio or pipewire-pulse endpoints.
//! The cpal ALSA host does not enumerate these server-side endpoints.

use std::io::{self, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::playback::PlaybackSink;

pub const INPUT_MONITOR: &str = "shield_in.monitor";
pub const OUTPUT_SINK: &str = "shield_out";
const SAMPLE_RATE: &str = "16000";
const PCM_FRAME_BYTES: usize = 8000;

fn pactl(arguments: &[&str]) -> Option<String> {
    let result = Command::new("pactl").args(arguments).output().ok()?;
    result
        .status
        .success()
        .then(|| String::from_utf8_lossy(&result.stdout).trim().to_string())
}

fn has_endpoint(list: &str, name: &str) -> bool {
    pactl(&["list", "short", list]).is_some_and(|devices| {
        devices
            .lines()
            .any(|row| row.split_whitespace().nth(1) == Some(name))
    })
}

pub fn has_input_monitor() -> bool {
    has_endpoint("sources", INPUT_MONITOR)
}

pub fn has_output_sink() -> bool {
    has_endpoint("sinks", OUTPUT_SINK)
}

pub fn default_sink() -> Option<String> {
    pactl(&["get-default-sink"]).filter(|name| !name.is_empty())
}

pub struct PulseStream {
    child: Child,
    stopped: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for PulseStream {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn command(program: &str, device: &str) -> Command {
    let mut command = Command::new(program);
    command.arg(format!("--device={device}")).args([
        "--client-name=shield-native-shell",
        "--raw",
        "--format=s16le",
        "--channels=1",
        "--rate",
        SAMPLE_RATE,
        "--latency-msec=100",
    ]);
    command
}

impl PulseStream {
    pub fn capture(
        mut on_frame: impl FnMut(Vec<u8>) + Send + 'static,
        on_error: impl FnOnce(io::Error) + Send + 'static,
    ) -> io::Result<Self> {
        let mut child = command("parec", INPUT_MONITOR)
            .stdout(Stdio::piped())
            .spawn()?;
        let mut pipe = child.stdout.take().expect("parec stdout is piped");
        let stopped = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stopped);
        let worker = thread::spawn(move || loop {
            let mut frame = vec![0; PCM_FRAME_BYTES];
            if let Err(error) = pipe.read_exact(&mut frame) {
                if !stop.load(Ordering::Acquire) {
                    on_error(error);
                }
                break;
            }
            if stop.load(Ordering::Acquire) {
                break;
            }
            on_frame(frame);
        });
        Ok(Self {
            child,
            stopped,
            worker: Some(worker),
        })
    }

    pub fn playback(
        device: &str,
        sink: Arc<Mutex<PlaybackSink>>,
        on_error: impl FnOnce(io::Error) + Send + 'static,
    ) -> io::Result<Self> {
        let mut child = command("pacat", device).stdin(Stdio::piped()).spawn()?;
        let mut pipe = child.stdin.take().expect("pacat stdin is piped");
        let stopped = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stopped);
        let worker = thread::spawn(move || {
            // Limit each write so the pipe does not add a separate long buffer.
            while !stop.load(Ordering::Acquire) {
                let samples = sink.lock().unwrap().take_available(160);
                if samples.is_empty() {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                let bytes: Vec<u8> = samples
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect();
                if let Err(error) = pipe.write_all(&bytes) {
                    if !stop.load(Ordering::Acquire) {
                        on_error(error);
                    }
                    break;
                }
            }
        });
        Ok(Self {
            child,
            stopped,
            worker: Some(worker),
        })
    }
}
