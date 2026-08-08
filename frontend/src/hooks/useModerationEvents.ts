import { useCallback, useEffect, useRef, useState } from 'react';
import { wsService } from '../services/websocket.service';
import type { ModerationEvent, ModerationStats } from '../types';

const MAX_EVENTS = 200;

function buildStats(events: ModerationEvent[]): ModerationStats {
  return events.reduce(
    (acc, event) => {
      acc.total++;
      switch (event.severity) {
        case 'safe':
          acc.safe++;
          break;
        case 'warn':
          acc.warned++;
          break;
        case 'flag':
          acc.flagged++;
          break;
        case 'mute':
          acc.muted++;
          break;
      }
      return acc;
    },
    { total: 0, safe: 0, warned: 0, flagged: 0, muted: 0 } as ModerationStats,
  );
}

/**
 * useModerationEvents
 *
 * Subscribes to live moderation events from the WebSocket service.
 * Maintains a rolling buffer (max 200 events) and computes stats.
 */
export function useModerationEvents(sessionId?: string) {
  const [events, setEvents] = useState<ModerationEvent[]>([]);
  const [stats, setStats] = useState<ModerationStats>({
    total: 0,
    safe: 0,
    warned: 0,
    flagged: 0,
    muted: 0,
  });
  const [latestEvent, setLatestEvent] = useState<ModerationEvent | null>(null);
  const eventsRef = useRef<ModerationEvent[]>([]);

  useEffect(() => {
    const unsubscribe = wsService.on<ModerationEvent>('moderation_event', (event) => {
      // Optionally filter by session
      if (sessionId && event.sessionId !== sessionId) return;

      const next = [event, ...eventsRef.current].slice(0, MAX_EVENTS);
      eventsRef.current = next;
      setEvents(next);
      setStats(buildStats(next));
      setLatestEvent(event);
    });

    return unsubscribe;
  }, [sessionId]);

  const clearEvents = useCallback(() => {
    eventsRef.current = [];
    setEvents([]);
    setStats({ total: 0, safe: 0, warned: 0, flagged: 0, muted: 0 });
    setLatestEvent(null);
  }, []);

  return { events, stats, latestEvent, clearEvents };
}
