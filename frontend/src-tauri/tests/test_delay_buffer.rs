//! Unit tests for the delay_buffer, intercept, and decision_sync modules.

#[path = "../src/config.rs"]
pub mod config;
#[path = "../src/delay_buffer.rs"]
pub mod delay_buffer;
#[path = "../src/intercept.rs"]
pub mod intercept;
#[path = "../src/decision_sync.rs"]
pub mod decision_sync;

use config::DelayBufferConfig;
use delay_buffer::DelayBuffer;
use intercept::{Interceptor, SubstitutionKind};
use decision_sync::{DecisionSync, ModerationDecisionEvent, InterceptOutcome};

#[test]
fn test_buffer_holds_chunks_until_delay_filled() {
    let config = DelayBufferConfig {
        delay_seconds: 0.5,
        ..Default::default()
    };
    let mut buffer = DelayBuffer::new(config);
    // delay_bytes = 16000 * 2 * 0.5 = 16000
    // so push chunk of 8000
    let chunk = vec![0u8; 8000];
    assert!(buffer.push_chunk(chunk.clone()).is_none());
    assert_eq!(buffer.buffered_chunks(), 1);
    
    // push 2nd chunk of 8000
    // buffer size goes to 16000 >= 16000 -> releases front chunk
    let released = buffer.push_chunk(chunk);
    assert!(released.is_some());
    assert_eq!(released.unwrap().len(), 8000);
    assert_eq!(buffer.buffered_chunks(), 1);
}

#[test]
fn test_buffer_default_delay_three_seconds() {
    let mut buffer = DelayBuffer::new(DelayBufferConfig::default());
    // Default: delay_seconds=3.0, sample_rate=16_000 (decisions.md D19)
    // delay_samples = 3.0 * 16000 = 48_000 samples
    // delay_bytes  = 48_000 * 2   = 96_000 bytes
    // 250ms chunk = 8_000 bytes → need 12 chunks to reach 96_000 bytes.
    // On the 12th push, buffered_bytes reaches 96_000 >= 96_000 → first release.
    let chunk = vec![0u8; 8000]; // 250 ms of 16 kHz i16 mono
    for i in 0..11 {
        assert!(
            buffer.push_chunk(chunk.clone()).is_none(),
            "Chunk {} released too early (expected None)",
            i
        );
    }
    // 12th chunk (index 11) fills the buffer exactly → triggers first release.
    assert!(
        buffer.push_chunk(chunk).is_some(),
        "Expected first chunk to be released after 12 × 250 ms = 3 s of audio"
    );
}


#[test]
fn test_interceptor_silence_substitution() {
    let interceptor = Interceptor::new(16000, 128);
    let chunk = vec![1u8; 8];
    let result = interceptor.substitute(&chunk, SubstitutionKind::Silence);
    assert_eq!(result, vec![0u8; 8]);
}

#[test]
fn test_interceptor_beep_nonzero() {
    let interceptor = Interceptor::new(16000, 128);
    let chunk = vec![0u8; 8];
    let result = interceptor.substitute(&chunk, SubstitutionKind::Beep);
    assert!(result.iter().any(|&b| b != 0));
}

#[test]
fn test_interceptor_beep_same_length() {
    let interceptor = Interceptor::new(16000, 128);
    let chunk = vec![0u8; 8000];
    let result = interceptor.substitute(&chunk, SubstitutionKind::Beep);
    assert_eq!(result.len(), chunk.len());
}

#[test]
fn test_decision_sync_late_decision() {
    let mut sync = DecisionSync::new();
    let event = ModerationDecisionEvent {
        chunk_index: 0,
        action: "mute".to_string(),
        decision_timestamp: 1.5,
        capture_timestamp: 0.0,
    };
    let outcome = sync.register_decision(event, 1);
    assert_eq!(outcome, InterceptOutcome::Late);
}

#[test]
fn test_decision_sync_mute_intercepted() {
    let mut sync = DecisionSync::new();
    let event = ModerationDecisionEvent {
        chunk_index: 5,
        action: "mute".to_string(),
        decision_timestamp: 1.5,
        capture_timestamp: 0.0,
    };
    let outcome = sync.register_decision(event, 3);
    assert_eq!(outcome, InterceptOutcome::Intercepted);
    
    let pending = sync.consume_pending(5);
    assert_eq!(pending, Some(SubstitutionKind::Silence));
}

#[test]
fn test_decision_sync_allow_passthrough() {
    let mut sync = DecisionSync::new();
    let event = ModerationDecisionEvent {
        chunk_index: 5,
        action: "allow".to_string(),
        decision_timestamp: 1.5,
        capture_timestamp: 0.0,
    };
    let outcome = sync.register_decision(event, 3);
    assert_eq!(outcome, InterceptOutcome::PassThrough);
}

#[test]
fn test_decision_sync_overlap_never_downgrades() {
    let mut sync = DecisionSync::new();
    // mute registered first → Silence pending
    sync.register_decision(ModerationDecisionEvent {
        chunk_index: 7,
        action: "mute".to_string(),
        decision_timestamp: 1.5,
        capture_timestamp: 0.0,
    }, 3);
    // overlapping "mask" must not downgrade Silence → Beep
    sync.register_decision(ModerationDecisionEvent {
        chunk_index: 7,
        action: "mask".to_string(),
        decision_timestamp: 1.6,
        capture_timestamp: 0.0,
    }, 3);
    assert_eq!(sync.consume_pending(7), Some(SubstitutionKind::Silence));

    // mask first, then mute → mute upgrades Beep → Silence
    sync.register_decision(ModerationDecisionEvent {
        chunk_index: 8,
        action: "mask".to_string(),
        decision_timestamp: 1.5,
        capture_timestamp: 0.0,
    }, 3);
    sync.register_decision(ModerationDecisionEvent {
        chunk_index: 8,
        action: "mute".to_string(),
        decision_timestamp: 1.6,
        capture_timestamp: 0.0,
    }, 3);
    assert_eq!(sync.consume_pending(8), Some(SubstitutionKind::Silence));

    // mute then allow/warn/flag_for_review → still Silence
    for action in ["allow", "warn", "flag_for_review"] {
        sync.register_decision(ModerationDecisionEvent {
            chunk_index: 9,
            action: "mute".to_string(),
            decision_timestamp: 1.5,
            capture_timestamp: 0.0,
        }, 3);
        let outcome = sync.register_decision(ModerationDecisionEvent {
            chunk_index: 9,
            action: action.to_string(),
            decision_timestamp: 1.6,
            capture_timestamp: 0.0,
        }, 3);
        assert_eq!(outcome, InterceptOutcome::PassThrough);
        assert_eq!(sync.consume_pending(9), Some(SubstitutionKind::Silence));
    }
}

#[test]
fn test_delay_buffer_reset_rewinds_cursors() {
    let mut buffer = DelayBuffer::new(DelayBufferConfig::default());
    let chunk = vec![0u8; 8000];
    for _ in 0..14 { // past the 12-chunk (3 s) default hold, so chunks are released
        buffer.push_chunk(chunk.clone());
    }
    assert!(buffer.write_cursor() > 0);
    assert!(buffer.read_cursor() > 0);
    assert!(buffer.buffered_chunks() > 0);

    buffer.reset();
    assert_eq!(buffer.write_cursor(), 0);
    assert_eq!(buffer.read_cursor(), 0);
    assert_eq!(buffer.buffered_chunks(), 0);
}

#[test]
fn test_decision_sync_reset_clears_pending_and_counts() {
    let mut sync = DecisionSync::new();
    sync.register_decision(ModerationDecisionEvent {
        chunk_index: 3,
        action: "mute".to_string(),
        decision_timestamp: 1.5,
        capture_timestamp: 0.0,
    }, 0);
    // Second decision → late (chunk 0 < read_cursor after a consume below)
    sync.register_decision(ModerationDecisionEvent {
        chunk_index: 0,
        action: "mute".to_string(),
        decision_timestamp: 1.5,
        capture_timestamp: 0.0,
    }, 5);
    assert!(sync.consume_pending(3).is_some()); // pending existed
    assert!(sync.stats().intercept_count > 0);

    sync.reset();
    let stats = sync.stats();
    assert_eq!(stats.intercept_count, 0);
    assert_eq!(stats.pass_through_count, 0);
    assert_eq!(stats.late_count, 0);
    assert_eq!(stats.no_decision_count, 0);
    // Pending map empty: same index now resolves as no_decision
    assert!(sync.consume_pending(3).is_none());
}

#[test]
fn test_decision_sync_stats_miss_rate() {
    let mut sync = DecisionSync::new();
    // 2 late decisions
    for i in 0..2 {
        sync.register_decision(ModerationDecisionEvent {
            chunk_index: i,
            action: "mute".to_string(),
            decision_timestamp: 1.5,
            capture_timestamp: 0.0,
        }, 10);
    }
    // 1 intercept decision
    sync.register_decision(ModerationDecisionEvent {
        chunk_index: 10,
        action: "mute".to_string(),
        decision_timestamp: 1.5,
        capture_timestamp: 0.0,
    }, 5);
    sync.consume_pending(10);
    
    let stats = sync.stats();
    assert_eq!(stats.late_count, 2);
    assert_eq!(stats.intercept_count, 1);
    
    let expected = 2.0 / 3.0;
    assert!((stats.miss_rate() - expected).abs() < 1e-6);
}
