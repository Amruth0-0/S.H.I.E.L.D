/**
 * Mock WebSocket Service — Development Only
 *
 * Emits simulated moderation events to the frontend without
 * requiring a real backend. Toggle via VITE_USE_MOCK_WS=true in .env.
 *
 * Usage: import and call startMockWs() in main.tsx when VITE_USE_MOCK_WS is true.
 *
 * Note: The demo mode (DemoContext / demo.service.ts) provides a richer
 * interactive experience with scripted scenarios and pipeline animation.
 * This mock is kept for env-var-driven headless testing.
 */

import { wsService } from './websocket.service';
import { DEMO_SCENARIOS } from './demo-scenarios';
import type { ModerationEvent } from '../types';

const MOCK_SESSION_ID = 'mock-session-0001';

function generateEvent(sessionId: string): ModerationEvent {
  const idx = Math.floor(Math.random() * DEMO_SCENARIOS.length);
  const scenario = DEMO_SCENARIOS[idx];

  return {
    id: crypto.randomUUID(),
    sessionId,
    timestamp: new Date().toISOString(),
    emotion: {
      emotion: scenario.emotion,
      confidence: scenario.emotionConfidence,
      timestamp: new Date().toISOString(),
    },
    toxicity: {
      label: scenario.toxicityLabel,
      confidence: scenario.toxicityConfidence,
      timestamp: new Date().toISOString(),
    },
    transcript: scenario.transcript,
    severity: scenario.severity,
    action: scenario.action,
  };
}

let mockInterval: ReturnType<typeof setInterval> | null = null;

export function startMockWs(intervalMs = 3000): void {
  console.info('[MockWS] Starting mock WebSocket — events every', intervalMs, 'ms');

  // Immediately emit session started
  setTimeout(() => {
    (wsService as unknown as { _dispatch: (t: string, p: unknown) => void })['_dispatch']?.(
      'session_started',
      { sessionId: MOCK_SESSION_ID },
    );
  }, 500);

  // Emit moderation events on interval
  mockInterval = setInterval(() => {
    const event = generateEvent(MOCK_SESSION_ID);
    wsService._dispatch('moderation_event', event);
  }, intervalMs);
}

export function stopMockWs(): void {
  if (mockInterval) {
    clearInterval(mockInterval);
    mockInterval = null;
    console.info('[MockWS] Mock WebSocket stopped.');
  }
}
