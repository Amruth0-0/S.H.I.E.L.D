import { useCallback, useEffect, useRef, useState } from 'react';
import { wsService } from '../services/websocket.service';
import type { TranscriptEvent } from '../types';

const MAX_LINES = 300;

/**
 * useLiveTranscript
 *
 * Subscribes to live `transcript` WebSocket messages (D22): one line per
 * transcribed utterance, clean ones included, oldest first. A line with an id
 * already shown replaces it in place. Keeps the newest 300 lines.
 */
export function useLiveTranscript(sessionId?: string) {
  const [lines, setLines] = useState<TranscriptEvent[]>([]);
  const linesRef = useRef<TranscriptEvent[]>([]);

  const add = useCallback((line: TranscriptEvent) => {
    const current = linesRef.current;
    const at = current.findIndex((l) => l.id === line.id);
    const next = at >= 0
      ? current.map((l, i) => (i === at ? line : l))
      : [...current, line].slice(-MAX_LINES);
    linesRef.current = next;
    setLines(next);
  }, []);

  useEffect(
    () =>
      wsService.on<TranscriptEvent>('transcript', (line) => {
        if (sessionId && line.sessionId !== sessionId) return;
        add(line);
      }),
    [sessionId, add],
  );

  const clearLines = useCallback(() => {
    linesRef.current = [];
    setLines([]);
  }, []);

  return { lines, clearLines };
}
