import { describe, it, expect } from 'vitest';
import { act, renderHook } from '@testing-library/react';
import { useModerationEvents } from '../useModerationEvents';
import { wsService } from '../../services/websocket.service';
import type { ModerationEvent } from '../../types';

const event = (id: string): ModerationEvent =>
  ({
    id,
    sessionId: 's',
    timestamp: '2026-10-13T21:00:00Z',
    severity: 'mute',
    action: 'mute',
    transcript: 'x',
    emotion: { emotion: 'angry', confidence: 0.9, timestamp: '' },
    toxicity: { label: 'toxic', confidence: 0.98, timestamp: '', isToxic: true, score: 0.98 },
  }) as ModerationEvent;

describe('useModerationEvents.clearEvents', () => {
  it('empties the feed, stats and latest event, then accepts new events', () => {
    const { result } = renderHook(() => useModerationEvents());
    act(() => result.current.addEvents([event('1'), event('2')]));
    expect(result.current.events).toHaveLength(2);

    act(() => result.current.clearEvents());
    expect(result.current.events).toHaveLength(0);
    expect(result.current.stats.total).toBe(0);
    expect(result.current.latestEvent).toBeNull();

    act(() => result.current.addEvents([event('3')]));
    expect(result.current.events.map((e) => e.id)).toEqual(['3']);
  });
});

describe('useModerationEvents feed', () => {
  it('keeps newest first, skips ids it already has and counts by severity', () => {
    const { result } = renderHook(() => useModerationEvents());
    act(() => result.current.addEvents([event('1'), event('2')])); // oldest first
    act(() => result.current.addEvents([event('2'), event('3')]));

    expect(result.current.events.map((e) => e.id)).toEqual(['3', '2', '1']);
    expect(result.current.latestEvent?.id).toBe('3');
    expect(result.current.stats).toMatchObject({ total: 3, muted: 3 });
  });

  it('caps the feed at 200 events, dropping the oldest', () => {
    const { result } = renderHook(() => useModerationEvents());
    act(() => result.current.addEvents(Array.from({ length: 205 }, (_, i) => event(String(i)))));

    expect(result.current.events).toHaveLength(200);
    expect(result.current.events[0].id).toBe('204');
    expect(result.current.events.at(-1)?.id).toBe('5');
  });

  it('takes live WebSocket moderation events', () => {
    const { result } = renderHook(() => useModerationEvents());
    act(() => wsService._dispatch('moderation_event', event('ws-1')));
    expect(result.current.latestEvent?.id).toBe('ws-1');
  });
});
