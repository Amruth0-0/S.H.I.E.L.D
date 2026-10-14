import { describe, it, expect } from 'vitest';
import { act, renderHook } from '@testing-library/react';
import { useModerationEvents } from '../useModerationEvents';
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
