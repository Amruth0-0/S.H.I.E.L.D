/**
 * Mock WebSocket Service — Development Only
 *
 * Emits simulated moderation events to the frontend without
 * requiring a real backend. Toggle via VITE_USE_MOCK_WS=true in .env.
 *
 * Usage: import and call startMockWs() in main.tsx when VITE_USE_MOCK_WS is true.
 */

import { wsService } from './websocket.service';
import type { ModerationEvent, Emotion, Severity, ModerationAction } from '../types';

const EMOTIONS: Emotion[] = ['neutral', 'angry', 'fear', 'sad', 'happy', 'disgust', 'surprise'];
const SEVERITIES: Severity[] = ['safe', 'safe', 'safe', 'warn', 'warn', 'flag', 'mute'];


const TRANSCRIPTS = [
  "That was a great game, well played!",
  "I can't believe you did that, seriously.",
  "You absolute idiot, get out of here.",
  "Let's calm down and talk this through.",
  "This is completely unacceptable behavior.",
  "Good job everyone, really proud of you.",
  "Watch your language, please.",
  "That was really impressive play!",
];

function randomFrom<T>(arr: T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

function generateEvent(sessionId: string): ModerationEvent {
  const emotion = randomFrom(EMOTIONS);
  const severity = randomFrom(SEVERITIES);
  const action = severity === 'mute' ? 'mute' : severity === 'flag' ? 'flag' : severity === 'warn' ? 'warn' : 'allow';

  return {
    id: crypto.randomUUID(),
    sessionId,
    timestamp: new Date().toISOString(),
    emotion: {
      emotion,
      confidence: 0.5 + Math.random() * 0.5,
      timestamp: new Date().toISOString(),
    },
    toxicity: {
      label: severity === 'mute' ? 'toxic' : severity === 'flag' ? 'harassment' : severity === 'warn' ? 'offensive' : 'safe',
      confidence: severity === 'safe' ? Math.random() * 0.3 : 0.5 + Math.random() * 0.5,
      timestamp: new Date().toISOString(),
    },
    transcript: randomFrom(TRANSCRIPTS),
    severity,
    action: action as ModerationAction,
  };
}

let mockInterval: ReturnType<typeof setInterval> | null = null;
const MOCK_SESSION_ID = 'mock-session-0001';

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
