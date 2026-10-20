import { describe, it, expect } from 'vitest';
import { act, renderHook } from '@testing-library/react';
import { useLiveTranscript } from '../useLiveTranscript';
import { wsService } from '../../services/websocket.service';
import type { TranscriptEvent } from '../../types';

const line = (id: string, text: string, action: TranscriptEvent['action'] = 'allow', sessionId = 's'): TranscriptEvent => ({
  id,
  sessionId,
  timestamp: '2026-10-18T12:00:00Z',
  text,
  action,
  severity: action === 'allow' ? 'safe' : 'mute',
  toxicityScore: action === 'allow' ? 0.01 : 0.97,
  startSec: 0,
  endSec: 1,
  startChunkIdx: 0,
  endChunkIdx: 3,
  eventId: action === 'allow' ? null : '7',
  persisted: action !== 'allow',
  untriggered: action === 'allow',
});

const send = (l: TranscriptEvent) => act(() => wsService._dispatch('transcript', l));

describe('useLiveTranscript', () => {
  it('keeps every line oldest first, clean ones included', () => {
    const { result } = renderHook(() => useLiveTranscript());
    send(line('a', 'see you at eight'));
    send(line('b', 'you idiot', 'mute'));
    expect(result.current.lines.map((l) => [l.text, l.action])).toEqual([
      ['see you at eight', 'allow'],
      ['you idiot', 'mute'],
    ]);
  });

  it('replaces a line with the same id in place and filters by session', () => {
    const { result } = renderHook(() => useLiveTranscript('s'));
    send(line('a', 'you'));
    send(line('b', 'other'));
    send(line('a', 'you idiot', 'mask'));
    send(line('c', 'elsewhere', 'allow', 'other-session'));
    expect(result.current.lines.map((l) => [l.id, l.text])).toEqual([
      ['a', 'you idiot'],
      ['b', 'other'],
    ]);
  });

  it('caps at 300 lines and clears', () => {
    const { result } = renderHook(() => useLiveTranscript());
    act(() => {
      for (let i = 0; i < 305; i++) wsService._dispatch('transcript', line(String(i), `line ${i}`));
    });
    expect(result.current.lines).toHaveLength(300);
    expect(result.current.lines[0].id).toBe('5');
    act(() => result.current.clearLines());
    expect(result.current.lines).toHaveLength(0);
  });
});
