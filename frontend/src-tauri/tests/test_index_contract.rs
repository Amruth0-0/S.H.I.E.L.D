//! Index-contract tests: drive the PlaybackPipeline exactly the way
//! `audio::capture` does (seq = pipeline write cursor, assigned per 250 ms
//! frame, never rewound) across a WS reconnect and a stop/start, and check
//! that a decision for `[start, end]` silences exactly those slots.
//!
//! The backend half of the contract is `backend/tests/test_index_contract.py`.

#[path = "../src/config.rs"]
pub mod config;
#[path = "../src/delay_buffer.rs"]
pub mod delay_buffer;
#[path = "../src/intercept.rs"]
pub mod intercept;
#[path = "../src/decision_sync.rs"]
pub mod decision_sync;
#[path = "../src/playback.rs"]
pub mod playback;

use config::DelayBufferConfig;
use decision_sync::InterceptOutcome;
use intercept::SubstitutionKind;
use playback::{PlaybackConfig, PlaybackPipeline};

const CHUNK_BYTES: usize = 8000;

/// Recognisable payload for slot `seq` (never all-zero).
fn frame(seq: u64) -> Vec<u8> {
    vec![(seq % 250) as u8 + 1; CHUNK_BYTES]
}

/// One capture-callback step: assign seq under the pipeline "lock" and push.
fn capture(pb: &mut PlaybackPipeline, released: &mut Vec<(u64, Vec<u8>)>) -> u64 {
    let seq = pb.write_cursor();
    if let Some(out) = pb.on_captured_frame(seq, frame(seq)) {
        // Which slot was released: the read cursor just moved past it.
        released.push((pb.read_cursor() - 1, out));
    }
    seq
}

fn silenced(released: &[(u64, Vec<u8>)]) -> Vec<u64> {
    released
        .iter()
        .filter(|(_, b)| b.iter().all(|x| *x == 0))
        .map(|(s, _)| *s)
        .collect()
}

fn assert_untouched_except(released: &[(u64, Vec<u8>)], substituted: &[u64]) {
    for (seq, bytes) in released {
        if !substituted.contains(seq) {
            assert_eq!(bytes, &frame(*seq), "slot {seq} must be released untouched");
        }
    }
}

#[test]
fn first_seq_is_zero_and_maps_to_first_buffer_slot() {
    let mut pb = PlaybackPipeline::new(DelayBufferConfig::default(), 16_000, 128);
    let mut released = Vec::new();
    assert_eq!(capture(&mut pb, &mut released), 0);
    // Mute slot 0 (the very first captured frame) while it is held.
    let out = pb.register_range(0, 0, "mute", 1.0, 0.5);
    assert_eq!(out, vec![(0, InterceptOutcome::Intercepted)]);
    for _ in 1..12 {
        capture(&mut pb, &mut released);
    }
    assert_eq!(silenced(&released), vec![0]);
    assert_untouched_except(&released, &[0]);
}

#[test]
fn offending_slot_silenced_across_reconnect_and_restart() {
    // Default 2 s delay: 7 slots held, slot k released when k+7 is captured.
    let mut pb = PlaybackPipeline::new(DelayBufferConfig::default(), 16_000, 128);
    let mut released = Vec::new();

    // ── Session 1 (first WS connection) ────────────────────────────────
    for _ in 0..12 {
        capture(&mut pb, &mut released);
    }
    // Backend flags the 500 ms window covering seqs 9..=10 — still held.
    let out = pb.register_range(9, 10, "mute", 1.0, 0.5);
    assert!(out.iter().all(|(_, o)| *o == InterceptOutcome::Intercepted));

    // ── WS reconnect: no shell reset; capture keeps counting ──────────
    for _ in 12..30 {
        capture(&mut pb, &mut released);
    }
    // Session 2 decisions use the same absolute seqs (frame header).
    let out = pb.register_range(25, 25, "mute", 2.0, 1.5);
    assert_eq!(out, vec![(25, InterceptOutcome::Intercepted)]);
    for _ in 30..40 {
        capture(&mut pb, &mut released);
    }
    assert_eq!(silenced(&released), vec![9, 10, 25]);
    assert_untouched_except(&released, &[9, 10, 25]);

    // ── stop/start capture: held audio flushed, seq NOT rewound ───────
    pb.flush();
    let first_new = capture(&mut pb, &mut released);
    assert_eq!(first_new, 40, "seq must continue after a flush");
    // A stale decision for audio that was flushed resolves as Late —
    // it can never hit the new session's slot 2 or 35.
    let stale = pb.register_range(35, 35, "mute", 3.0, 2.5);
    assert_eq!(stale, vec![(35, InterceptOutcome::Late)]);
    let out = pb.register_range(42, 42, "mute", 3.0, 2.5);
    assert_eq!(out, vec![(42, InterceptOutcome::Intercepted)]);
    for _ in 0..15 {
        capture(&mut pb, &mut released);
    }
    assert_eq!(silenced(&released), vec![9, 10, 25, 42]);
    assert_untouched_except(&released, &[9, 10, 25, 42]);
}

#[test]
fn late_allow_does_not_count_as_miss() {
    let config = DelayBufferConfig { delay_seconds: 0.5, ..Default::default() };
    let mut pb = PlaybackPipeline::new(config, 16_000, 128);
    let mut released = Vec::new();
    for _ in 0..6 {
        capture(&mut pb, &mut released);
    }
    assert_eq!(pb.register_range(0, 1, "allow", 1.0, 0.0)[0].1, InterceptOutcome::Late);
    assert_eq!(pb.stats().late_count, 0);
    assert_eq!(pb.stats().miss_rate, 0.0);

    assert_eq!(pb.register_range(2, 2, "mute", 1.0, 0.0)[0].1, InterceptOutcome::Late);
    // Slot 5 is still held → intercepted on release.
    assert_eq!(pb.register_range(5, 5, "mute", 1.0, 0.0)[0].1, InterceptOutcome::Intercepted);
    capture(&mut pb, &mut released);
    let stats = pb.stats();
    assert_eq!((stats.late_count, stats.late_pass_through_count), (1, 2));
    // 1 late mute vs 1 intercepted slot; untouched releases don't dilute it.
    assert!((stats.miss_rate - 0.5).abs() < 1e-9);
}

#[test]
fn playback_config_controls_substitution_and_bypass() {
    let mut pb = PlaybackPipeline::new(DelayBufferConfig::default(), 16_000, 128);
    let mut released = Vec::new();

    // mask → silence when the user picked "silence".
    pb.set_config(PlaybackConfig {
        mask_substitution: SubstitutionKind::Silence,
        ..PlaybackConfig::default()
    });
    capture(&mut pb, &mut released);
    pb.register_range(0, 0, "mask", 1.0, 0.0);
    // Fill the default 3 s hold (12 slots) so slot 0 is released.
    for _ in 0..11 {
        capture(&mut pb, &mut released);
    }
    assert_eq!(silenced(&released), vec![0]);

    // Changing delay flushes held audio but keeps the index space.
    let next = pb.write_cursor();
    assert!(pb.set_config(PlaybackConfig { delay_seconds: 0.5, ..pb.config().clone() }));
    assert_eq!(pb.buffered_chunks(), 0);
    assert_eq!(pb.write_cursor(), next);
    // Same effective delay → no flush.
    assert!(!pb.set_config(PlaybackConfig {
        mask_substitution: SubstitutionKind::Beep,
        ..pb.config().clone()
    }));

    // Intercept disabled: zero delay, decisions ignored.
    pb.set_config(PlaybackConfig { intercept_enabled: false, ..pb.config().clone() });
    let mut bypass = Vec::new();
    let seq = capture(&mut pb, &mut bypass);
    assert_eq!(bypass.len(), 1, "bypass releases immediately");
    assert_eq!(bypass[0].0, seq);
    let out = pb.register_range(seq + 1, seq + 1, "mute", 1.0, 0.0);
    assert_eq!(out[0].1, InterceptOutcome::PassThrough);
    capture(&mut pb, &mut bypass);
    assert!(silenced(&bypass).is_empty());
}
