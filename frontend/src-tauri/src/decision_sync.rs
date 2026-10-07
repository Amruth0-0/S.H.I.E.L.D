#![allow(dead_code)]
//! Decision synchroniser — matches backend moderation decisions to buffered audio.
//!
//! When the backend emits a moderation decision for a chunk that is still in the
//! delay buffer, the interceptor substitutes that chunk before it is released.
//! When the decision arrives after the chunk has already left the buffer (late
//! decision), the event is logged distinctly and the fallback strategy applied.
//!
//! # Fallback Strategy (Late Decisions)
//! When a decision arrives too late to intercept, S.H.I.E.L.D. drops to
//! Phase 1 post-hoc mode for that segment: the decision is logged with
//! outcome=`late` and no audio substitution is attempted. This is the
//! documented fallback — it preserves audio quality for false-positives
//! while still producing an audit record for every flagged segment.

use std::collections::HashMap;
use crate::intercept::SubstitutionKind;

/// A moderation decision from the backend for a specific chunk.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ModerationDecisionEvent {
    /// Shell slot this decision applies to: the 0-based `seq` the chunk was
    /// captured (and buffered, and sent to the backend) under.
    pub chunk_index: u64,
    /// Moderation action: "allow" | "warn" | "mask" | "mute" | "flag_for_review"
    pub action: String,
    /// Unix timestamp (seconds) when the decision was produced by the backend.
    pub decision_timestamp: f64,
    /// Unix timestamp (seconds) when the chunk was captured.
    pub capture_timestamp: f64,
}

/// The result of attempting to register a moderation decision.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterceptOutcome {
    /// Decision arrived in time — chunk substituted before playback.
    Intercepted,
    /// Decision arrived in time — action was allow/warn, no substitution needed.
    PassThrough,
    /// Decision arrived after chunk left the buffer — Phase 1 post-hoc fallback.
    Late,
    /// Chunk index not found in pending map (already processed or unknown).
    NotFound,
}

/// Coordinates intercept decisions for buffered audio.
#[allow(dead_code)]
pub struct DecisionSync {
    /// Maps chunk_index → SubstitutionKind for pending decisions.
    pending: HashMap<u64, SubstitutionKind>,
    /// Count of on-time intercepts.
    pub intercept_count: u64,
    /// Count of pass-through (allow/warn) decisions.
    pub pass_through_count: u64,
    /// Count of late mute/mask decisions (harmful audio already played).
    pub late_count: u64,
    /// Count of late allow/warn/flag decisions (nothing to intercept).
    pub late_pass_through_count: u64,
    /// Count of chunks released without a decision (timed out waiting).
    pub no_decision_count: u64,
}

impl Default for DecisionSync {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionSync {
    /// Creates a new, empty DecisionSync.
    pub fn new() -> Self {
        Self {
            pending: HashMap::new(),
            intercept_count: 0,
            pass_through_count: 0,
            late_count: 0,
            late_pass_through_count: 0,
            no_decision_count: 0,
        }
    }

    /// Registers a new decision event.
    pub fn register_decision(&mut self, event: ModerationDecisionEvent, read_cursor: u64) -> InterceptOutcome {
        if event.chunk_index < read_cursor {
            let latency_ms = (event.decision_timestamp - event.capture_timestamp) * 1000.0;
            if is_intercept_action(&event.action) {
                log::warn!(
                    "[LATE_DECISION] chunk_index={} action={} latency_ms={:.1} capture_ts={:.3} decision_ts={:.3}",
                    event.chunk_index,
                    event.action,
                    latency_ms,
                    event.capture_timestamp,
                    event.decision_timestamp
                );
                self.late_count += 1;
            } else {
                // A late allow/warn changes nothing about what was played,
                // so it is not a missed intercept.
                self.late_pass_through_count += 1;
            }
            return InterceptOutcome::Late;
        }

        match event.action.as_str() {
            "mute" => {
                // Mute is the strongest action — it always (re)applies.
                self.pending.insert(event.chunk_index, SubstitutionKind::Silence);
                InterceptOutcome::Intercepted
            }
            "mask" => {
                // Never downgrade: keep Silence if a mute is already pending
                // for the same chunk.
                let downgrade_from_silence = matches!(
                    self.pending.get(&event.chunk_index),
                    Some(SubstitutionKind::Silence)
                );
                if !downgrade_from_silence {
                    self.pending.insert(event.chunk_index, SubstitutionKind::Beep);
                }
                InterceptOutcome::Intercepted
            }
            // "allow", "warn", "flag_for_review" all map to pass-through.
            // A pass-through decision never replaces a pending
            // substitution — earlier mute/mask for the same chunk stands.
            "allow" | "warn" | "flag_for_review" => {
                self.pass_through_count += 1;
                InterceptOutcome::PassThrough
            }
            _ => {
                self.pass_through_count += 1;
                InterceptOutcome::PassThrough
            }
        }
    }

    /// Retrieves and removes the substitution for the given chunk index.
    pub fn consume_pending(&mut self, chunk_index: u64) -> Option<SubstitutionKind> {
        if let Some(kind) = self.pending.remove(&chunk_index) {
            self.intercept_count += 1;
            Some(kind)
        } else {
            self.no_decision_count += 1;
            None
        }
    }

    /// Drops all pending substitutions and zeroes the statistics.
    ///
    /// Called on backend session reset (WS reconnect): index-space resets
    /// on both sides, so stale pending substitutions from the previous
    /// session would reference chunks that no longer exist.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.intercept_count = 0;
        self.pass_through_count = 0;
        self.late_count = 0;
        self.late_pass_through_count = 0;
        self.no_decision_count = 0;
    }

    /// Returns the current statistics of the sync operation.
    pub fn stats(&self) -> DecisionSyncStats {
        DecisionSyncStats {
            intercept_count: self.intercept_count,
            pass_through_count: self.pass_through_count,
            late_count: self.late_count,
            late_pass_through_count: self.late_pass_through_count,
            no_decision_count: self.no_decision_count,
            miss_rate: self.calculate_miss_rate(),
            false_mute_rate: 0.0,
        }
    }

    fn calculate_miss_rate(&self) -> f64 {
        miss_rate(self.intercept_count, self.late_count)
    }
}

/// True for actions that substitute audio (the only ones that can be "missed").
pub fn is_intercept_action(action: &str) -> bool {
    matches!(action, "mute" | "mask")
}

/// Fraction of mute/mask slots whose decision arrived after the slot was
/// played. Slots released without any decision are not misses.
fn miss_rate(intercept_count: u64, late_count: u64) -> f64 {
    let total = intercept_count + late_count;
    if total == 0 {
        0.0
    } else {
        late_count as f64 / total as f64
    }
}

/// Statistics collected by the DecisionSync module.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DecisionSyncStats {
    pub intercept_count: u64,
    pub pass_through_count: u64,
    pub late_count: u64,
    pub late_pass_through_count: u64,
    pub no_decision_count: u64,
    /// Derived: late_count / (intercept_count + late_count) — mute/mask miss rate
    pub miss_rate: f64,
    /// Derived: pass_through_count for chunks that were substituted despite safe content
    /// This field is informational (set to 0.0 — requires ground-truth labels to compute).
    pub false_mute_rate: f64,
}

impl DecisionSyncStats {
    /// Returns the computed miss rate.
    pub fn miss_rate(&self) -> f64 {
        miss_rate(self.intercept_count, self.late_count)
    }
}
