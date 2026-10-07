import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';

const invoke = vi.fn().mockResolvedValue('');
vi.mock('@tauri-apps/api/core', () => ({ invoke }));

import { wsService } from '../websocket.service';
import {
  captureTimestampFor,
  recordCaptureTimestamp,
  startChunkDecisionBridge,
} from '../chunkDecisionBridge';

const flush = () => new Promise((r) => setTimeout(r, 0));

describe('chunkDecisionBridge', () => {
  let stop: () => void;

  beforeEach(() => {
    (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__ = {};
    invoke.mockClear();
    stop = startChunkDecisionBridge();
  });

  afterEach(() => {
    stop();
    delete (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__;
  });

  it('forwards the inclusive seq range with the real capture timestamp', async () => {
    recordCaptureTimestamp(40, 1_700_000_000.25);
    wsService._dispatch('chunk_decision', {
      type: 'chunk_decision',
      start_chunk_idx: 40,
      end_chunk_idx: 41,
      action: 'mute',
    });
    await flush();

    expect(invoke).toHaveBeenCalledTimes(1);
    const [cmd, args] = invoke.mock.calls[0];
    expect(cmd).toBe('register_moderation_decision');
    expect(args).toMatchObject({
      chunkIndex: 40,
      endChunkIdx: 41,
      action: 'mute',
      captureTimestamp: 1_700_000_000.25,
    });
    // decision time is "now", so latency is measured against real capture.
    expect(args.decisionTimestamp - args.captureTimestamp).toBeGreaterThan(1);
  });

  it('ignores chunk_processed acknowledgements (they carry no action)', async () => {
    wsService._dispatch('chunk_processed', {
      type: 'chunk_processed',
      start_chunk_idx: 40,
      end_chunk_idx: 41,
    });
    await flush();
    expect(invoke).not.toHaveBeenCalled();
  });

  it('does not reset the shell pipeline on a new WS session', async () => {
    wsService._dispatch('connection_established', { type: 'connection_established' });
    await flush();
    expect(invoke).not.toHaveBeenCalled();
  });

  it('keeps a bounded capture-timestamp history', () => {
    for (let seq = 0; seq < 600; seq++) recordCaptureTimestamp(seq, seq);
    expect(captureTimestampFor(0)).toBeUndefined();
    expect(captureTimestampFor(599)).toBe(599);
  });
});
