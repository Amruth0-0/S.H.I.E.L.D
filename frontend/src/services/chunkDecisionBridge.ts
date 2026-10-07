/**
 * chunkDecisionBridge.ts
 *
 * Bridges the backend WebSocket decision feed into the native shell.
 *
 * The backend's inference worker emits `chunk_decision` messages that carry a
 * moderation `action` for the inclusive shell-slot range
 * `[start_chunk_idx, end_chunk_idx]`. This service forwards those decisions
 * into the native shell's `register_moderation_decision` IPC command so the
 * delay-buffer / intercept pipeline can act on them before playback.
 *
 * Index contract: the indices are the shell's own `seq`s (0-based, never
 * rewound), echoed back by the backend from the binary frame header. A WS
 * reconnect therefore needs no shell reset — the backend keeps using the
 * absolute seqs it receives.
 */

import { wsService } from './websocket.service';
import { isTauri } from './nativeAudioBridge';
import type { ChunkDecisionEvent } from '../types';

type Unsubscribe = () => void;

/** How many recent seq → capture-time entries to keep (~2 min at 4 Hz). */
const CAPTURE_TS_HISTORY = 512;
const captureTimestamps = new Map<number, number>();

/**
 * Record when shell slot `seq` was captured (Unix seconds, from the
 * `audio_chunk` event's `capture_ts`). Used so late-decision latency in the
 * shell is measured from real capture time.
 */
export function recordCaptureTimestamp(seq: number, captureTs: number): void {
  captureTimestamps.set(seq, captureTs);
  if (captureTimestamps.size > CAPTURE_TS_HISTORY) {
    // Maps iterate in insertion order → the first key is the oldest.
    const oldest = captureTimestamps.keys().next().value;
    if (oldest !== undefined) captureTimestamps.delete(oldest);
  }
}

/** Capture time of `seq`, or `undefined` if it is no longer (or never was) known. */
export function captureTimestampFor(seq: number): number | undefined {
  return captureTimestamps.get(seq);
}

async function invokeRegisterDecision(event: ChunkDecisionEvent): Promise<void> {
  if (!isTauri()) return;
  const decisionTimestamp = Date.now() / 1000;
  try {
    const { invoke } = await import('@tauri-apps/api/core');
    await invoke('register_moderation_decision', {
      chunkIndex: event.start_chunk_idx,
      endChunkIdx: event.end_chunk_idx,
      action: event.action,
      decisionTimestamp,
      // Unknown capture time → report zero latency rather than a bogus one.
      captureTimestamp: captureTimestampFor(event.start_chunk_idx) ?? decisionTimestamp,
    });
  } catch (err) {
    console.warn('[ChunkDecisionBridge] register_moderation_decision failed:', err);
  }
}

/**
 * Subscribe to `chunk_decision` WebSocket messages and forward their
 * moderation `action` to the native shell's decision pipeline.
 *
 * Returns an unsubscribe function.
 */
export function startChunkDecisionBridge(): Unsubscribe {
  const handler = (event: unknown) => {
    const e = event as ChunkDecisionEvent;
    if (e && typeof e === 'object' && e.action) {
      void invokeRegisterDecision(e);
    }
  };
  return wsService.on<ChunkDecisionEvent>('chunk_decision', handler);
}
