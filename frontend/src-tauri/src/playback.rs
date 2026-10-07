//! Playback pipeline — ties DelayBuffer, DecisionSync and Interceptor together.
//!
//! This is the production wiring for the delay-buffer intercept design:
//! captured PCM chunks flow through the DelayBuffer, pending decisions from
//! DecisionSync cause the Interceptor to substitute flagged chunks, and the
//! resulting stream is pushed to the shared output ring that the cpal
//! output stream plays back.

#![allow(dead_code)]

use std::collections::VecDeque;

use crate::config::DelayBufferConfig;
use crate::delay_buffer::DelayBuffer;
use crate::decision_sync::{DecisionSync, InterceptOutcome, ModerationDecisionEvent};
use crate::intercept::{Interceptor, SubstitutionKind};

/// Coordinates capture → delay → intercept → playback.
pub struct PlaybackPipeline {
    delay_buffer: DelayBuffer,
    decision_sync: DecisionSync,
    interceptor: Interceptor,
}

impl PlaybackPipeline {
    pub fn new(config: DelayBufferConfig, sample_rate: u32, fade_samples: usize) -> Self {
        Self {
            delay_buffer: DelayBuffer::new(config),
            decision_sync: DecisionSync::new(),
            interceptor: Interceptor::new(sample_rate, fade_samples),
        }
    }

    /// Registers a backend moderation decision.
    pub fn register_decision(
        &mut self,
        event: ModerationDecisionEvent,
        read_cursor: u64,
    ) -> InterceptOutcome {
        self.decision_sync.register_decision(event, read_cursor)
    }

    /// Pushes a captured chunk through the delay buffer.
    ///
    /// Returns the released (and possibly substituted) chunk once the delay
    /// window is full, or `None` while the buffer is still filling.
    pub fn on_captured_chunk(&mut self, chunk: Vec<u8>) -> Option<Vec<u8>> {
        let released = self.delay_buffer.push_chunk(chunk)?;
        // The released chunk is the one the read_cursor has just moved past.
        let idx = self.delay_buffer.read_cursor().saturating_sub(1);

        match self.decision_sync.consume_pending(idx) {
            Some(SubstitutionKind::Silence) => Some(self.interceptor.substitute(&released, SubstitutionKind::Silence)),
            Some(SubstitutionKind::Beep) => Some(self.interceptor.substitute(&released, SubstitutionKind::Beep)),
            None => Some(released),
        }
    }

    pub fn buffered_chunks(&self) -> usize {
        self.delay_buffer.buffered_chunks()
    }

    pub fn write_cursor(&self) -> u64 {
        self.delay_buffer.write_cursor()
    }

    pub fn read_cursor(&self) -> u64 {
        self.delay_buffer.read_cursor()
    }

    pub fn stats(&self) -> crate::decision_sync::DecisionSyncStats {
        self.decision_sync.stats()
    }

    /// Resets the delay buffer and decision synchroniser to a clean
    /// state, realigning shell-side chunk indices with a fresh backend
    /// streaming session (see `DelayBuffer::reset`).
    pub fn reset(&mut self) {
        self.delay_buffer.reset();
        self.decision_sync.reset();
    }
}

/// Shared ring of released samples consumed by the cpal output stream.
#[derive(Default)]
pub struct PlaybackSink {
    samples: VecDeque<i16>,
}

impl PlaybackSink {
    pub fn push_chunk(&mut self, chunk: &[u8]) {
        for pair in chunk.chunks_exact(2) {
            self.samples.push_back(i16::from_le_bytes([pair[0], pair[1]]));
        }
    }

    /// Pops up to `n` samples for the output callback.
    pub fn drain(&mut self, n: usize) -> VecDeque<i16> {
        let mut out = VecDeque::with_capacity(n);
        for _ in 0..n {
            match self.samples.pop_front() {
                Some(s) => out.push_back(s),
                None => {
                    out.push_back(0); // underrun → silence
                }
            }
        }
        out
    }

    /// Discards all queued samples (used on backend session reset).
    pub fn reset(&mut self) {
        self.samples.clear();
    }
}
