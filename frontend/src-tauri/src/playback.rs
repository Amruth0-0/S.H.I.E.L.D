//! Playback pipeline — ties DelayBuffer, DecisionSync and Interceptor together.
//!
//! This is the production wiring for the delay-buffer intercept design:
//! captured PCM chunks flow through the DelayBuffer, pending decisions from
//! DecisionSync cause the Interceptor to substitute flagged chunks, and the
//! resulting stream is pushed to the shared output ring that the cpal
//! output stream plays back.
//!
//! # Index contract
//! Every captured 250 ms chunk is pushed under its shell `seq` (0-based,
//! monotonic for the lifetime of the app, never rewound). The same `seq`
//! goes to the backend in the binary frame header, and decisions come back
//! as an inclusive `[start_chunk_idx, end_chunk_idx]` range of those seqs,
//! so the slot a decision names is exactly the slot that gets substituted.

#![allow(dead_code)]

use std::collections::VecDeque;

use crate::config::DelayBufferConfig;
use crate::delay_buffer::DelayBuffer;
use crate::decision_sync::{DecisionSync, InterceptOutcome, ModerationDecisionEvent};
use crate::intercept::{Interceptor, SubstitutionKind};

/// User-facing playback settings (Settings page → `set_playback_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlaybackConfig {
    /// Delay window held back before playback.
    pub delay_seconds: f64,
    /// When false the buffer is bypassed (zero delay) and decisions are
    /// not applied.
    pub intercept_enabled: bool,
    /// Substitution used for `mask` decisions. `mute` is always silence.
    pub mask_substitution: SubstitutionKind,
}

impl Default for PlaybackConfig {
    fn default() -> Self {
        Self {
            delay_seconds: DelayBufferConfig::default().delay_seconds,
            intercept_enabled: true,
            mask_substitution: SubstitutionKind::Beep,
        }
    }
}

/// Coordinates capture → delay → intercept → playback.
pub struct PlaybackPipeline {
    delay_buffer: DelayBuffer,
    decision_sync: DecisionSync,
    interceptor: Interceptor,
    base_config: DelayBufferConfig,
    config: PlaybackConfig,
}

impl PlaybackPipeline {
    pub fn new(config: DelayBufferConfig, sample_rate: u32, fade_samples: usize) -> Self {
        let playback_config = PlaybackConfig {
            delay_seconds: config.delay_seconds,
            ..PlaybackConfig::default()
        };
        Self {
            delay_buffer: DelayBuffer::new(config.clone()),
            decision_sync: DecisionSync::new(),
            interceptor: Interceptor::new(sample_rate, fade_samples),
            base_config: config,
            config: playback_config,
        }
    }

    /// Registers a backend moderation decision for a single slot.
    pub fn register_decision(
        &mut self,
        event: ModerationDecisionEvent,
        read_cursor: u64,
    ) -> InterceptOutcome {
        self.decision_sync.register_decision(event, read_cursor)
    }

    /// Registers a decision for the inclusive slot range `[start, end]`
    /// against the current read cursor. Returns one outcome per slot.
    ///
    /// With intercept disabled nothing is registered (every slot is
    /// `PassThrough`): there is no buffer to substitute in.
    pub fn register_range(
        &mut self,
        start: u64,
        end: u64,
        action: &str,
        decision_timestamp: f64,
        capture_timestamp: f64,
    ) -> Vec<(u64, InterceptOutcome)> {
        let (start, end) = (start.min(end), start.max(end));
        let read_cursor = self.read_cursor();
        (start..=end)
            .map(|idx| {
                let outcome = if self.config.intercept_enabled {
                    self.decision_sync.register_decision(
                        ModerationDecisionEvent {
                            chunk_index: idx,
                            action: action.to_string(),
                            decision_timestamp,
                            capture_timestamp,
                        },
                        read_cursor,
                    )
                } else {
                    InterceptOutcome::PassThrough
                };
                (idx, outcome)
            })
            .collect()
    }

    /// Pushes a captured chunk under the next sequential index.
    ///
    /// Returns the released (and possibly substituted) chunk once the delay
    /// window is full, or `None` while the buffer is still filling.
    pub fn on_captured_chunk(&mut self, chunk: Vec<u8>) -> Option<Vec<u8>> {
        let seq = self.delay_buffer.write_cursor();
        self.on_captured_frame(seq, chunk)
    }

    /// Pushes the chunk captured as shell slot `seq` through the delay
    /// buffer, substituting it on release if a decision is pending for
    /// exactly that `seq`.
    pub fn on_captured_frame(&mut self, seq: u64, chunk: Vec<u8>) -> Option<Vec<u8>> {
        let (idx, released) = self.delay_buffer.push_indexed(seq, chunk)?;
        match self.decision_sync.consume_pending(idx) {
            Some(SubstitutionKind::Silence) => {
                Some(self.interceptor.substitute(&released, SubstitutionKind::Silence))
            }
            Some(SubstitutionKind::Beep) => {
                Some(self.interceptor.substitute(&released, self.config.mask_substitution))
            }
            None => Some(released),
        }
    }

    pub fn config(&self) -> &PlaybackConfig {
        &self.config
    }

    /// Applies new user settings. Returns true when the effective delay
    /// changed, in which case held audio is flushed (the caller should also
    /// clear the playback sink) so the new delay starts cleanly; the index
    /// space is unaffected.
    pub fn set_config(&mut self, config: PlaybackConfig) -> bool {
        let effective = |c: &PlaybackConfig| if c.intercept_enabled { c.delay_seconds } else { 0.0 };
        let delay_changed = effective(&self.config) != effective(&config);
        self.config = config;
        if delay_changed {
            self.delay_buffer.set_config(DelayBufferConfig {
                delay_seconds: effective(&self.config),
                ..self.base_config.clone()
            });
            self.flush();
        }
        delay_changed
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

    /// Resets the delay buffer and decision synchroniser to index 0.
    /// Only for tests / a brand-new index space.
    pub fn reset(&mut self) {
        self.delay_buffer.reset();
        self.decision_sync.reset();
    }

    /// Drops held audio and pending decisions without rewinding the index
    /// space: the next frame keeps its `seq`, and decisions for anything
    /// pushed before the flush resolve as `Late`.
    pub fn flush(&mut self) {
        let next = self.delay_buffer.write_cursor();
        self.delay_buffer.reset_to(next);
        self.decision_sync.reset();
    }
}

/// Bound the output queue to one second of 16 kHz mono audio, independently
/// of the delay buffer. Drop the oldest samples if playback falls behind.
const MAX_PLAYBACK_SAMPLES: usize = 16_000;

/// Shared ring of released samples consumed by the output stream.
#[derive(Default)]
pub struct PlaybackSink {
    samples: VecDeque<i16>,
}

impl PlaybackSink {
    pub fn push_chunk(&mut self, chunk: &[u8]) {
        let incoming = chunk.chunks_exact(2);
        let retained = incoming.len().min(MAX_PLAYBACK_SAMPLES);
        let excess = (self.samples.len() + retained).saturating_sub(MAX_PLAYBACK_SAMPLES);
        self.samples.drain(..excess);
        self.samples.extend(
            incoming
                .skip(chunk.len() / 2 - retained)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]])),
        );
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

    /// Takes queued samples without padding for the Linux output pipe.
    #[cfg(target_os = "linux")]
    pub fn take_available(&mut self, n: usize) -> Vec<i16> {
        self.samples.drain(..n.min(self.samples.len())).collect()
    }

    /// Pops one sample for the output callback (silence on underrun).
    pub fn pop_sample(&mut self) -> i16 {
        self.samples.pop_front().unwrap_or(0)
    }

    /// Discards all queued samples (used on backend session reset).
    pub fn reset(&mut self) {
        self.samples.clear();
    }
}
