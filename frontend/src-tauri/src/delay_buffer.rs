#![allow(dead_code)]
//! Client-side playback delay buffer for live audio intercept.
//!
//! Audio is held back by `config.delay_seconds` before release. This gives the
//! backend pipeline time to produce a moderation decision for the same segment
//! while it is still buffered — enabling true pre-playback intercept.

use std::collections::VecDeque;
use crate::config::DelayBufferConfig;

/// Ring buffer that holds outgoing PCM audio for the configured delay window.
#[allow(dead_code)]
pub struct DelayBuffer {
    config: DelayBufferConfig,
    /// Ring of complete 250ms chunks, each tagged with its shell `seq`.
    chunks: VecDeque<(u64, Vec<u8>)>,
    /// Total bytes currently held in the buffer.
    buffered_bytes: usize,
    /// Index (`seq`) the next pushed chunk will get: last pushed seq + 1.
    write_cursor: u64,
    /// Index (`seq`) of the next chunk to release: last released seq + 1.
    /// Every index `< read_cursor` has already left the buffer.
    read_cursor: u64,
}

impl DelayBuffer {
    /// Initialises an empty DelayBuffer.
    pub fn new(config: DelayBufferConfig) -> Self {
        Self {
            config,
            chunks: VecDeque::new(),
            buffered_bytes: 0,
            write_cursor: 0,
            read_cursor: 0,
        }
    }

    /// Pushes a new chunk to the back of the buffer, indexed by `write_cursor`.
    ///
    /// If the buffer has reached or exceeded its configured delay capacity,
    /// this pops the oldest chunk from the front and returns it, advancing
    /// the read cursor. Otherwise, returns `None`.
    pub fn push_chunk(&mut self, chunk: Vec<u8>) -> Option<Vec<u8>> {
        let seq = self.write_cursor;
        self.push_indexed(seq, chunk).map(|(_, c)| c)
    }

    /// Pushes the chunk captured as shell slot `seq` (the same `seq` that is
    /// sent to the backend in the binary frame header) and returns the
    /// released `(seq, chunk)`, if any.
    ///
    /// `seq` must be strictly increasing; it becomes the index decisions
    /// are matched against, so buffer slot == backend chunk index by
    /// construction (see `.superpowers/context/delay-buffer-intercept.md`).
    pub fn push_indexed(&mut self, seq: u64, chunk: Vec<u8>) -> Option<(u64, Vec<u8>)> {
        debug_assert!(seq >= self.write_cursor, "seq must not go backwards");
        if self.chunks.is_empty() {
            // Nothing held: everything before `seq` has (conceptually) left.
            self.read_cursor = seq;
        }
        self.buffered_bytes += chunk.len();
        self.chunks.push_back((seq, chunk));
        self.write_cursor = seq + 1;

        if self.buffered_bytes >= self.config.delay_bytes() {
            if let Some((released_seq, released_chunk)) = self.chunks.pop_front() {
                self.buffered_bytes -= released_chunk.len();
                self.read_cursor = released_seq + 1;
                return Some((released_seq, released_chunk));
            }
        }
        None
    }

    /// Returns the number of chunks currently held in the buffer.
    pub fn buffered_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Returns the current write cursor (total chunks pushed).
    pub fn write_cursor(&self) -> u64 {
        self.write_cursor
    }

    /// Clears all buffered state and rewinds both cursors to zero.
    pub fn reset(&mut self) {
        self.reset_to(0);
    }

    /// Clears all buffered audio and places both cursors at `next_seq`.
    ///
    /// The shell never rewinds `seq` in production (it is monotonic for
    /// the lifetime of the app), so a flush keeps the index space intact:
    /// any decision for an index `< next_seq` is reported as late.
    pub fn reset_to(&mut self, next_seq: u64) {
        self.chunks.clear();
        self.buffered_bytes = 0;
        self.write_cursor = next_seq;
        self.read_cursor = next_seq;
    }

    /// Replaces the delay configuration (takes effect on the next push).
    pub fn set_config(&mut self, config: DelayBufferConfig) {
        self.config = config;
    }

    /// Returns the current read cursor (total chunks released).
    pub fn read_cursor(&self) -> u64 {
        self.read_cursor
    }

    /// Returns the number of samples representing the delay window.
    pub fn delay_samples(&self) -> usize {
        self.config.delay_samples()
    }

    /// Returns whether the buffer contains at least the configured delay bytes.
    pub fn is_buffer_full(&self) -> bool {
        self.buffered_bytes >= self.config.delay_bytes()
    }
}
