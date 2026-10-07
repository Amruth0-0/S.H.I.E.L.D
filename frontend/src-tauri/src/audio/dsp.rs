//! Sample-format, channel and rate conversion between the device and the
//! 16 kHz mono i16 chunk contract.
//!
//! Capture devices rarely run at 16 kHz mono (48 kHz stereo f32 is typical
//! for PipeWire/WASAPI/Core Audio). Chunking device samples as if they were
//! 16 kHz mono would make every "250 ms" frame the wrong length and the seq
//! timeline drift against wall-clock time, so all capture goes through
//! [`FrameAssembler`] and all playback through [`OutputResampler`].
//!
//! Linear interpolation is used in both directions: it is cheap enough for
//! the audio thread and adequate for speech moderation (the backend models
//! are trained on 16 kHz speech; the band above 8 kHz is discarded anyway).

#![allow(dead_code)]

/// Streaming linear resampler for a mono f32 signal (any ratio).
#[derive(Debug, Clone)]
pub struct LinearResampler {
    /// Input samples advanced per output sample (`in_rate / out_rate`).
    step: f64,
    /// Fractional position of the next output between `prev` and the next input.
    t: f64,
    prev: Option<f32>,
}

impl LinearResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        assert!(in_rate > 0 && out_rate > 0, "sample rates must be non-zero");
        Self { step: in_rate as f64 / out_rate as f64, t: 0.0, prev: None }
    }

    /// Feeds mono input samples, appending resampled output to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        for &x in input {
            let prev = *self.prev.get_or_insert(x);
            while self.t < 1.0 {
                out.push(prev + (x - prev) * self.t as f32);
                self.t += self.step;
            }
            self.t -= 1.0;
            self.prev = Some(x);
        }
    }
}

/// Converts interleaved device samples (any rate / channel count, already
/// as f32 in [-1, 1]) into 16 kHz mono i16 frames of a fixed length.
#[derive(Debug, Clone)]
pub struct FrameAssembler {
    channels: usize,
    frame_len: usize,
    resampler: LinearResampler,
    mono: Vec<f32>,
    resampled: Vec<f32>,
    pending: Vec<i16>,
}

impl FrameAssembler {
    pub fn new(device_rate: u32, channels: u16, target_rate: u32, frame_len: usize) -> Self {
        Self {
            channels: channels.max(1) as usize,
            frame_len,
            resampler: LinearResampler::new(device_rate, target_rate),
            mono: Vec::new(),
            resampled: Vec::new(),
            pending: Vec::with_capacity(frame_len * 2),
        }
    }

    /// Downmixes, resamples and quantises `interleaved`, returning every
    /// frame of exactly `frame_len` samples that is now complete.
    pub fn push(&mut self, interleaved: &[f32]) -> Vec<Vec<i16>> {
        self.mono.clear();
        let ch = self.channels;
        self.mono.extend(
            interleaved
                .chunks_exact(ch)
                .map(|frame| frame.iter().sum::<f32>() / ch as f32),
        );
        self.resampled.clear();
        self.resampler.process(&self.mono, &mut self.resampled);
        self.pending.extend(self.resampled.iter().map(|&s| f32_to_i16(s)));

        let mut frames = Vec::new();
        while self.pending.len() >= self.frame_len {
            frames.push(self.pending.drain(..self.frame_len).collect());
        }
        frames
    }
}

/// Pull-based resampler from the 16 kHz mono sink to the output device rate.
#[derive(Debug, Clone)]
pub struct OutputResampler {
    step: f64,
    t: f64,
    prev: f32,
    cur: f32,
}

impl OutputResampler {
    pub fn new(sink_rate: u32, device_rate: u32) -> Self {
        assert!(sink_rate > 0 && device_rate > 0, "sample rates must be non-zero");
        // `t` starts at 1.0 so the first call pulls the first sink sample.
        Self { step: sink_rate as f64 / device_rate as f64, t: 1.0, prev: 0.0, cur: 0.0 }
    }

    /// Produces the next device-rate mono sample, pulling sink samples
    /// (as f32 in [-1, 1]) as needed.
    pub fn next_sample(&mut self, pull: &mut impl FnMut() -> f32) -> f32 {
        while self.t >= 1.0 {
            self.prev = self.cur;
            self.cur = pull();
            self.t -= 1.0;
        }
        let y = self.prev + (self.cur - self.prev) * self.t as f32;
        self.t += self.step;
        y
    }
}

pub fn f32_to_i16(s: f32) -> i16 {
    (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
}

pub fn i16_to_f32(s: i16) -> f32 {
    s as f32 / i16::MAX as f32
}
