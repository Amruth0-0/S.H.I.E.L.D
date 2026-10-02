#![allow(dead_code)]
//! Audio intercept — substitutes flagged PCM segments before playback.
//!
//! On a mute/mask decision, this module replaces the corresponding buffered
//! chunk with silence or a 1 kHz beep tone, applying a short linear fade at
//! the splice boundaries to avoid audible clicks.

use std::f64::consts::PI;

/// Kind of audio substitution to apply to a flagged chunk.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubstitutionKind {
    /// Replace flagged audio with digital silence (all zeros).
    Silence,
    /// Replace flagged audio with a 1 kHz beep tone.
    Beep,
}

/// Applies audio substitutions (silence or beep) with fade-in and fade-out.
#[allow(dead_code)]
pub struct Interceptor {
    sample_rate: u32,
    fade_samples: usize,
}

impl Interceptor {
    /// Creates a new `Interceptor` with the given sample rate and fade length.
    pub fn new(sample_rate: u32, fade_samples: usize) -> Self {
        Self {
            sample_rate,
            fade_samples,
        }
    }

    /// Substitutes a chunk of raw little-endian i16 samples with either silence or a beep.
    pub fn substitute(&self, chunk: &[u8], kind: SubstitutionKind) -> Vec<u8> {
        let mut samples = bytes_to_i16(chunk);
        let num_samples = samples.len();

        match kind {
            SubstitutionKind::Silence => {
                samples.fill(0);
            }
            SubstitutionKind::Beep => {
                samples = self.generate_beep_i16(num_samples);
            }
        }

        apply_fade(&mut samples, self.fade_samples);
        i16_to_bytes(&samples)
    }

    /// Generates a 1 kHz sine wave at half amplitude (16_000) for the given length.
    fn generate_beep_i16(&self, num_samples: usize) -> Vec<i16> {
        let mut beep = Vec::with_capacity(num_samples);
        let frequency = 1000.0;
        let amplitude = 16_000.0;

        for i in 0..num_samples {
            let t = i as f64 / self.sample_rate as f64;
            let sample = (t * frequency * 2.0 * PI).sin() * amplitude;
            beep.push(sample as i16);
        }

        beep
    }
}

/// Applies a linear fade-in over the first `fade_len` samples and a
/// linear fade-out over the last `fade_len` samples.
fn apply_fade(samples: &mut [i16], fade_len: usize) {
    let len = samples.len();
    if len == 0 {
        return;
    }

    let actual_fade_len = fade_len.min(len / 2);

    for i in 0..actual_fade_len {
        let fade_factor = i as f32 / actual_fade_len as f32;
        samples[i] = (samples[i] as f32 * fade_factor) as i16;
    }

    for i in 0..actual_fade_len {
        let idx = len - 1 - i;
        let fade_factor = i as f32 / actual_fade_len as f32;
        samples[idx] = (samples[idx] as f32 * fade_factor) as i16;
    }
}

/// Interprets bytes as little-endian i16 samples.
fn bytes_to_i16(bytes: &[u8]) -> Vec<i16> {
    let mut samples = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
        samples.push(sample);
    }
    samples
}

/// Converts i16 samples back to little-endian bytes.
fn i16_to_bytes(samples: &[i16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}
