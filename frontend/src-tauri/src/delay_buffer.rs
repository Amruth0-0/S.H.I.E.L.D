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
    /// Ring of complete 250ms chunks.
    chunks: VecDeque<Vec<u8>>,
    /// Total bytes currently held in the buffer.
    buffered_bytes: usize,
    /// Monotonically increasing chunk counter (wraps never in practice).
    write_cursor: u64,
    /// Cursor pointing at the next chunk to release.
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

    /// Pushes a new chunk to the back of the buffer.
    ///
    /// If the buffer has reached or exceeded its configured delay capacity,
    /// this pops the oldest chunk from the front and returns it, advancing
    /// the read cursor. Otherwise, returns `None`.
    pub fn push_chunk(&mut self, chunk: Vec<u8>) -> Option<Vec<u8>> {
        self.buffered_bytes += chunk.len();
        self.chunks.push_back(chunk);
        self.write_cursor += 1;

        if self.buffered_bytes >= self.config.delay_bytes() {
            if let Some(released_chunk) = self.chunks.pop_front() {
                self.buffered_bytes -= released_chunk.len();
                self.read_cursor += 1;
                return Some(released_chunk);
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
