/**
 * protectionStatus.ts
 *
 * Whether live moderation is actually running, in one sentence for the
 * Console. "Protected" needs every link: backend up, models loaded, a
 * session, capture running and the WebSocket connected. Anything else says
 * which link is missing; the Console never shows "all good" by default.
 */

import type { ConnectionStatus } from '../types';

export type ProtectionLevel =
  /** Every link up: speech is being moderated. */
  | 'protected'
  /** Nothing running yet, and nothing is wrong. */
  | 'idle'
  /** Running, but something degrades it (paused, reconnecting). */
  | 'warning'
  /** Something is broken: audio is NOT being moderated. */
  | 'off'
  /** Demo Mode: scripted events, no real audio. */
  | 'demo';

export interface ProtectionInput {
  isDemoMode: boolean;
  /** /health answered at least once. */
  healthChecked: boolean;
  backendOnline: boolean;
  /** /health pipeline.ready (null = unknown, e.g. an older backend). */
  modelsReady: boolean | null;
  wsStatus: ConnectionStatus;
  /** The WebSocket stopped retrying. */
  wsGaveUp: boolean;
  /** Message from the backend's WebSocket `error` (e.g. models unavailable). */
  wsServerError: string | null;
  hasSession: boolean;
  sessionError: string | null;
  captureStatus: 'idle' | 'requesting' | 'streaming' | 'paused' | 'error';
  captureError: string | null;
  /** Native shell: audio really goes through the delay buffer. */
  isTauri: boolean;
  interceptEnabled: boolean;
  delaySeconds: number;
  substitutionMode: 'silence' | 'beep';
}

export interface ProtectionStatus {
  level: ProtectionLevel;
  title: string;
  detail: string;
  /** Offer a "Retry connection" action. */
  canRetry: boolean;
}

export function protectionStatus(i: ProtectionInput): ProtectionStatus {
  const s = (level: ProtectionLevel, title: string, detail: string, canRetry = false) => ({
    level,
    title,
    detail,
    canRetry,
  });

  if (i.isDemoMode) {
    return s('demo', 'DEMO MODE', 'Scripted conversation; no microphone and nothing is moderated.');
  }
  if (!i.healthChecked) return s('idle', 'CHECKING BACKEND…', 'Contacting the moderation server.');
  if (!i.backendOnline) {
    return s('off', 'NOT PROTECTED — BACKEND OFFLINE', 'Start the FastAPI backend; nothing can be moderated.', true);
  }
  if (i.modelsReady === false) {
    return s('off', 'NOT PROTECTED — MODELS NOT LOADED', 'The backend runs without its models. Settings → System Status shows which one.');
  }
  if (i.sessionError) return s('off', 'NOT PROTECTED — NO SESSION', i.sessionError);
  if (i.captureStatus === 'error') {
    return s('off', 'NOT PROTECTED — CAPTURE FAILED', i.captureError ?? 'Audio capture stopped.');
  }

  const capturing = i.captureStatus === 'streaming';
  if (!i.hasSession || !(capturing || i.captureStatus === 'paused')) {
    return s('idle', 'NOT CAPTURING', 'Press Start to begin moderating.');
  }

  if (i.wsServerError && i.wsStatus !== 'connected') {
    return s('off', 'NOT PROTECTED — BACKEND REFUSED', i.wsServerError, true);
  }
  if (i.wsStatus !== 'connected') {
    return i.wsGaveUp
      ? s('off', 'NOT PROTECTED — CONNECTION LOST', 'Audio is not reaching the backend.', true)
      : s('warning', 'RECONNECTING…', 'Audio is not reaching the backend until the connection is back.');
  }
  if (i.captureStatus === 'paused') {
    return s(
      'warning',
      'PAUSED — NOT MODERATING',
      i.isTauri ? 'Audio keeps playing, uncensored, until you resume.' : 'Resume to continue moderating.',
    );
  }

  if (!i.isTauri) {
    return s('protected', 'MODERATING', 'Browser preview: decisions are shown, audio is not delayed or censored.');
  }
  if (!i.interceptEnabled) {
    return s('warning', 'MODERATING — NO DELAY BUFFER', 'Decisions are shown, but audio plays without being censored.');
  }
  const censored = i.substitutionMode === 'beep' ? 'beeped (muted speech: silenced)' : 'silenced';
  return s(
    'protected',
    'PROTECTED',
    `Audio plays ${i.delaySeconds.toFixed(1)} s late; flagged speech is ${censored} before anyone hears it.`,
  );
}
