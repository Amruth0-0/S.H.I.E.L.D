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
 * Subscribes to live moderation events from the WebSocket service; REST
 * results can be merged in with `addEvents` (deduplicated by event id).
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

  /** Prepend events (given oldest first), skipping ids already present. */
  const prepend = useCallback((incoming: ModerationEvent[]) => {
    const known = new Set(eventsRef.current.map((e) => e.id));
    const fresh = incoming.filter((e) => !known.has(e.id));
    if (fresh.length === 0) return;
    const next = [...fresh.reverse(), ...eventsRef.current].slice(0, MAX_EVENTS);
    eventsRef.current = next;
    setEvents(next);
    setStats(buildStats(next));
    setLatestEvent(next[0]);
  }, []);

  useEffect(() => {
    const unsubscribe = wsService.on<ModerationEvent>('moderation_event', (event) => {
      // Optionally filter by session
      if (sessionId && event.sessionId !== sessionId) return;
      prepend([event]);
    });

    return unsubscribe;
  }, [sessionId, prepend]);

  /**
   * Add events that arrived over REST rather than the WebSocket (e.g. the
   * response of POST /sessions/{id}/analyze-text), oldest first.
   */
  const addEvents = useCallback(
    (incoming: ModerationEvent[]) => {
      prepend(incoming.filter((e) => !sessionId || e.sessionId === sessionId));
    },
    [sessionId, prepend],
  );

  const clearEvents = useCallback(() => {
    eventsRef.current = [];
    setEvents([]);
    setStats({ total: 0, safe: 0, warned: 0, flagged: 0, muted: 0 });
    setLatestEvent(null);
  }, []);

  return { events, stats, latestEvent, clearEvents, addEvents };
}
