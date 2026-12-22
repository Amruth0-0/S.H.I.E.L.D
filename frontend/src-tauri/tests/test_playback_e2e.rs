//! Headless end-to-end test for the PlaybackPipeline wiring:
//! DelayBuffer → DecisionSync → Interceptor → released chunk bytes.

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
use decision_sync::{InterceptOutcome, ModerationDecisionEvent};
use playback::PlaybackPipeline;

const CHUNK_BYTES: usize = 8000; // 250 ms of 16 kHz i16 mono

fn is_silence(chunk: &[u8]) -> bool {
    chunk.iter().all(|b| *b == 0)
}

fn is_beep(chunk: &[u8]) -> bool {
    // Beep = non-zero, non-uniform substitution
    chunk.iter().any(|b| *b != 0) && !chunk.windows(2).all(|w| w[0] == w[1])
}

#[test]
fn headless_pipeline_substitution_ranges() {
    // 0.25 s delay → every push releases exactly one chunk.
    let config = DelayBufferConfig {
        delay_seconds: 0.25,
        ..Default::default()
    };
    let mut pipeline = PlaybackPipeline::new(config, 16_000, 128);

    // Register the mute decision for chunks 4..=6 up-front.
    for idx in 4..=6 {
        let outcome = pipeline.register_decision(
            ModerationDecisionEvent {
                chunk_index: idx,
                action: "mute".to_string(),
                decision_timestamp: 1.0,
                capture_timestamp: 0.0,
            },
            pipeline.read_cursor(),
        );
        assert_eq!(outcome, InterceptOutcome::Intercepted);
    }

    let mut released: Vec<Vec<u8>> = Vec::new();

    // Feed chunks 0..=3 (nothing registered yet) — released untouched.
    for _ in 0..4 {
        let chunk = vec![0x3C_u8; CHUNK_BYTES];
        if let Some(rel) = pipeline.on_captured_chunk(chunk) {
            released.push(rel);
        }
    }

    // Register the mask decision for chunks 10..=12 (in time: read_cursor=4).
    for idx in 10..=12 {
        let outcome = pipeline.register_decision(
            ModerationDecisionEvent {
                chunk_index: idx,
                action: "mask".to_string(),
                decision_timestamp: 1.0,
                capture_timestamp: 0.0,
            },
            pipeline.read_cursor(),
        );
        assert_eq!(outcome, InterceptOutcome::Intercepted);
    }

    // Feed the remaining chunks.
    for _ in 4..20 {
        let chunk = vec![0x3C_u8; CHUNK_BYTES];
        if let Some(rel) = pipeline.on_captured_chunk(chunk) {
            released.push(rel);
        }
    }

    assert_eq!(released.len(), 20);

    for (idx, rel) in released.iter().enumerate() {
        if (4..=6).contains(&idx) {
            assert!(is_silence(rel), "chunk {idx} should be silenced");
        } else if (10..=12).contains(&idx) {
            assert!(is_beep(rel), "chunk {idx} should be a beep");
            assert!(!is_silence(rel));
        } else {
            assert!(
                rel.iter().all(|b| *b == 0x3C),
                "chunk {idx} should be untouched original bytes"
            );
        }
    }
}

#[test]
fn headless_pipeline_late_decision_not_applied() {
    let config = DelayBufferConfig {
        delay_seconds: 0.25,
        ..Default::default()
    };
    let mut pipeline = PlaybackPipeline::new(config, 16_000, 128);

    let mut released: Vec<Vec<u8>> = Vec::new();
    for _ in 0..6 {
        let chunk = vec![0x3C_u8; CHUNK_BYTES];
        if let Some(rel) = pipeline.on_captured_chunk(chunk) {
            released.push(rel);
        }
    }

    // Decision arrived after the chunk left the buffer → Late, not applied.
    let outcome = pipeline.register_decision(
        ModerationDecisionEvent {
            chunk_index: 2,
            action: "mute".to_string(),
            decision_timestamp: 1.0,
            capture_timestamp: 0.0,
        },
        pipeline.read_cursor(),
    );
    assert_eq!(outcome, InterceptOutcome::Late);

    // Released chunk 2 was already handed out — byte-wise it is the original.
    assert!(released[2].iter().all(|b| *b == 0x3C));

    // No pending substitution leaked from the late decision.
    let stats = pipeline.stats();
    assert_eq!(stats.late_count, 1);
}

#[test]
fn released_playback_queue_keeps_only_the_latest_second() {
    let mut sink = playback::PlaybackSink::default();
    for sample in 1_i16..=5 {
        sink.push_chunk(&sample.to_le_bytes().repeat(4_000));
    }
    let played = sink.drain(16_001);
    assert_eq!(played[0], 2);
    assert_eq!(played[15_999], 5);
    assert_eq!(played[16_000], 0);
}
