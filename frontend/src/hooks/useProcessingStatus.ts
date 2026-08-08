import { useEffect, useState } from 'react';
import { wsService } from '../services/websocket.service';
import type { ProcessingStage, ProcessingStatusEvent } from '../types';

interface ProcessingState {
  currentStage: ProcessingStage;
  chunkIndex: number;
  elapsedMs: number | null;
  history: ProcessingStatusEvent[];
}

const MAX_HISTORY = 20;

/**
 * useProcessingStatus
 *
 * Subscribes to 'processing_status' WebSocket events emitted by the backend
 * as each audio chunk travels through the moderation pipeline.
 *
 * Returns the current active stage and a rolling history for timeline display.
 */
export function useProcessingStatus(sessionId?: string) {
  const [state, setState] = useState<ProcessingState>({
    currentStage: 'idle',
    chunkIndex: 0,
    elapsedMs: null,
    history: [],
  });

  useEffect(() => {
    const unsubscribe = wsService.on<ProcessingStatusEvent>(
      'processing_status',
      (event) => {
        if (sessionId && event.sessionId !== sessionId) return;

        setState((prev) => ({
          currentStage: event.stage,
          chunkIndex: event.chunkIndex,
          elapsedMs: event.elapsedMs ?? null,
          history: [event, ...prev.history].slice(0, MAX_HISTORY),
        }));
      },
    );

    return unsubscribe;
  }, [sessionId]);

  const resetStatus = () => {
    setState({ currentStage: 'idle', chunkIndex: 0, elapsedMs: null, history: [] });
  };

  return { ...state, resetStatus };
}
