/**
 * demo.service.ts
 *
 * Self-contained demo orchestrator for the S.H.I.E.L.D. frontend.
 *
 * Simulates the full moderation pipeline entirely in the browser:
 *   1. Creates a fake session (dispatches `session_started`)
 *   2. Cycles through curated scenarios from demo-scenarios.ts
 *   3. For each scenario, animates through pipeline stages:
 *        capturing → emotion_detection → transcription → toxicity_analysis → decision
 *   4. Emits the final `moderation_event` and a live `transcript` line via wsService._dispatch
 *   5. Supports start / pause / stop lifecycle
 *
 * All events are dispatched through the existing wsService singleton so that
 * every hook, context, and component in the app reacts exactly as it would
 * with a real backend — zero UI code changes needed for consumption.
 */

import { wsService } from './websocket.service';
import { DEMO_SCENARIOS, DEMO_UPLOAD_SCENARIO } from './demo-scenarios';
import type {
  ModerationEvent,
  ProcessingStage,
  AudioUploadResult,
  TranscriptEvent,
} from '../types';
import { toxicityScore } from '../utils/formatters';

// ─── Constants ───────────────────────────────────────────────────────────────

const DEMO_SESSION_ID = 'demo-session-' + Date.now().toString(36);

/** Time between full event cycles (ms) */
const EVENT_INTERVAL_MS = 2800;

/** Durations for each pipeline stage (ms) — must sum < EVENT_INTERVAL_MS */
const STAGE_DURATIONS: { stage: ProcessingStage; durationMs: number }[] = [
  { stage: 'capturing',          durationMs: 400 },
  { stage: 'emotion_detection',  durationMs: 350 },
  { stage: 'transcription',      durationMs: 500 },
  { stage: 'toxicity_analysis',  durationMs: 350 },
  { stage: 'decision',           durationMs: 200 },
];

// ─── State ───────────────────────────────────────────────────────────────────

let _isActive = false;
let _isPaused = false;
let _scenarioIndex = 0;
let _chunkIndex = 0;
let _eventTimer: ReturnType<typeof setTimeout> | null = null;
let _stageTimers: ReturnType<typeof setTimeout>[] = [];
let _sessionId = DEMO_SESSION_ID;

// ─── Helpers ─────────────────────────────────────────────────────────────────

function dispatchProcessingStatus(stage: ProcessingStage, elapsedMs: number) {
  (wsService as unknown as { _dispatch: (t: string, p: unknown) => void })._dispatch(
    'processing_status',
    {
      stage,
      sessionId: _sessionId,
      chunkIndex: _chunkIndex,
      elapsedMs,
    },
  );
}

function dispatchModerationEvent(event: ModerationEvent) {
  (wsService as unknown as { _dispatch: (t: string, p: unknown) => void })._dispatch(
    'moderation_event',
    event,
  );
}

/** The live `transcript` line the backend would send with `event` (D22). */
function dispatchTranscript(event: ModerationEvent) {
  const line: TranscriptEvent = {
    id: `${event.id}-line`,
    sessionId: event.sessionId,
    timestamp: event.timestamp,
    text: event.transcript,
    action: event.action,
    severity: event.severity,
    toxicityScore: toxicityScore(event.toxicity),
    startSec: 0,
    endSec: 0,
    startChunkIdx: 0,
    endChunkIdx: 0,
    eventId: event.id,
    persisted: false,
    untriggered: event.action === 'allow',
  };
  (wsService as unknown as { _dispatch: (t: string, p: unknown) => void })._dispatch('transcript', line);
}

function buildEventFromScenario(index: number): ModerationEvent {
  const scenario = DEMO_SCENARIOS[index % DEMO_SCENARIOS.length];
  return {
    id: `demo-evt-${Date.now()}-${index}`,
    sessionId: _sessionId,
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

// ─── Pipeline Animation ─────────────────────────────────────────────────────

function animatePipeline(onComplete: () => void) {
  let cumulativeDelay = 0;

  STAGE_DURATIONS.forEach(({ stage, durationMs }) => {
    const timer = setTimeout(() => {
      if (!_isActive || _isPaused) return;
      dispatchProcessingStatus(stage, durationMs);
    }, cumulativeDelay);
    _stageTimers.push(timer);
    cumulativeDelay += durationMs;
  });

  // After all stages complete, emit idle and call onComplete
  const finalTimer = setTimeout(() => {
    if (!_isActive || _isPaused) return;
    dispatchProcessingStatus('idle', 0);
    onComplete();
  }, cumulativeDelay + 100);
  _stageTimers.push(finalTimer);
}

// ─── Event Loop ──────────────────────────────────────────────────────────────

function scheduleNextEvent() {
  if (!_isActive || _isPaused) return;

  _eventTimer = setTimeout(() => {
    if (!_isActive || _isPaused) return;

    _chunkIndex++;

    // Animate through pipeline stages, then emit the moderation event
    animatePipeline(() => {
      const event = buildEventFromScenario(_scenarioIndex);
      dispatchModerationEvent(event);
      dispatchTranscript(event);

      _scenarioIndex++;
      // Loop back to start when all scenarios are exhausted
      if (_scenarioIndex >= DEMO_SCENARIOS.length) {
        _scenarioIndex = 0;
      }

      // Schedule next event
      scheduleNextEvent();
    });
  }, EVENT_INTERVAL_MS);
}

// ─── Public API ──────────────────────────────────────────────────────────────

export function startDemo(): string {
  if (_isActive) stopDemo();

  _sessionId = 'demo-session-' + Date.now().toString(36);
  _isActive = true;
  _isPaused = false;
  _scenarioIndex = 0;
  _chunkIndex = 0;

  // Dispatch session_started
  (wsService as unknown as { _dispatch: (t: string, p: unknown) => void })._dispatch(
    'session_started',
    { sessionId: _sessionId },
  );

  // Begin event loop after a brief delay (let UI render)
  setTimeout(() => scheduleNextEvent(), 1000);

  console.info('[DemoService] Demo started — session:', _sessionId);
  return _sessionId;
}

export function pauseDemo(): void {
  _isPaused = true;
  _clearTimers();
  console.info('[DemoService] Demo paused.');
}

export function resumeDemo(): void {
  if (!_isActive) return;
  _isPaused = false;
  scheduleNextEvent();
  console.info('[DemoService] Demo resumed.');
}

export function stopDemo(): void {
  _clearTimers();

  if (_isActive) {
    (wsService as unknown as { _dispatch: (t: string, p: unknown) => void })._dispatch(
      'session_ended',
      { sessionId: _sessionId },
    );
  }

  _isActive = false;
  _isPaused = false;
  _scenarioIndex = 0;
  _chunkIndex = 0;

  // Reset processing status to idle
  dispatchProcessingStatus('idle', 0);

  console.info('[DemoService] Demo stopped.');
}

export function isDemoActive(): boolean {
  return _isActive;
}

export function isDemoPaused(): boolean {
  return _isPaused;
}

export function getDemoSessionId(): string {
  return _sessionId;
}

/**
 * Simulate a file upload analysis result.
 * Returns a promise that resolves after a realistic delay.
 */
export function simulateUploadAnalysis(
  _fileName: string,
): Promise<AudioUploadResult> {
  const s = DEMO_UPLOAD_SCENARIO;

  return new Promise((resolve) => {
    let cumulativeDelay = 0;

    // Animate pipeline stages
    STAGE_DURATIONS.forEach(({ stage, durationMs }) => {
      setTimeout(() => {
        dispatchProcessingStatus(stage, durationMs);
      }, cumulativeDelay);
      cumulativeDelay += durationMs;
    });

    // Emit idle + resolve
    setTimeout(() => {
      dispatchProcessingStatus('idle', 0);

      const now = new Date().toISOString();
      const event: ModerationEvent = {
        id: `demo-upload-${Date.now()}`,
        sessionId: _sessionId || 'demo-upload-session',
        timestamp: now,
        transcript: s.transcript,
        emotion: { emotion: s.emotion, confidence: s.emotionConfidence, timestamp: now },
        toxicity: { label: s.toxicityLabel, confidence: s.toxicityConfidence, timestamp: now },
        severity: s.severity,
        action: s.action,
        startSec: 0,
        endSec: 12,
      };
      resolve({
        sessionId: event.sessionId,
        eventId: event.id,
        transcript: event.transcript,
        emotion: event.emotion,
        toxicity: event.toxicity,
        severity: event.severity,
        action: event.action,
        reason: 'Simulated decision (Demo Mode).',
        events: [event],
        chunksAnalyzed: 48,
        speechChunks: 40,
        durationSec: 12,
      });
    }, cumulativeDelay + 200);
  });
}

// ─── Private ─────────────────────────────────────────────────────────────────

function _clearTimers(): void {
  if (_eventTimer) {
    clearTimeout(_eventTimer);
    _eventTimer = null;
  }
  _stageTimers.forEach(clearTimeout);
  _stageTimers = [];
}
