#![allow(dead_code)]
//! Runtime configuration for the S.H.I.E.L.D. delay buffer.

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DelayBufferConfig {
    pub delay_seconds: f64,
    pub sample_rate: u32,
    pub fade_samples: usize,
}

impl Default for DelayBufferConfig {
    fn default() -> Self {
        Self {
            delay_seconds: 3.0,
            sample_rate: 16_000,
            fade_samples: 128,
        }
    }
}

impl DelayBufferConfig {
    /// Returns the number of samples representing the configured delay window.
    pub fn delay_samples(&self) -> usize {
        (self.delay_seconds * self.sample_rate as f64) as usize
    }

    /// Returns the number of bytes representing the configured delay window.
    pub fn delay_bytes(&self) -> usize {
        self.delay_samples() * 2
    }
}
