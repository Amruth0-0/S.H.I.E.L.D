/**
 * chunkDecisionBridge.ts
 *
 * Bridges the backend WebSocket decision feed into the native shell.
 *
 * The backend emits `chunk_processed` messages that carry a moderation
 * `action` for the acknowledged chunk. This service forwards those decisions
 * into the native shell's `register_moderation_decision` IPC command so the
 * delay-buffer / intercept pipeline can act on them before playback.
 */

import { wsService } from './websocket.service';
import { isTauri } from './nativeAudioBridge';
import type { ChunkProcessedEvent } from '../types';

type Unsubscribe = () => void;

async function invokeRegisterDecision(event: ChunkProcessedEvent): Promise<void> {
  if (!isTauri()) return;
  try {
    const { invoke } = await import('@tauri-apps/api/core');
    await invoke('register_moderation_decision', {
      chunkIndex: event.start_chunk_idx,
      action: event.action ?? 'allow',
      decisionTimestamp: Date.now() / 1000,
      captureTimestamp: Date.now() / 1000,
    });
  } catch (err) {
    console.warn('[ChunkDecisionBridge] register_moderation_decision failed:', err);
  }
}

/**
 * Subscribe to `chunk_processed` WebSocket messages and forward their
 * moderation `action` to the native shell's decision pipeline.
 *
 * Returns an unsubscribe function.
 */
export function startChunkDecisionBridge(): Unsubscribe {
  const handler = (event: unknown) => {
    const e = event as ChunkProcessedEvent;
    if (e && typeof e === 'object' && e.action) {
      void invokeRegisterDecision(e);
    }
  };
  return wsService.on<ChunkProcessedEvent>('chunk_processed', handler);
}
