import { useEffect, useSyncExternalStore } from 'react';
import { healthApi } from '../services/api.service';

const POLL_INTERVAL_MS = 15_000;

/**
 * Engine settings the backend reports as /health `pipeline.config`
 * (backend/pipeline/factory.py `engine_config`; shown in SettingsPage "Decision Rules").
 */
export interface EngineConfig {
  toxicityModel?: string;
  asrFallback?: string;
  /** Live transcript mode (`PIPELINE_TRANSCRIBE_ALL`, D22): every utterance is transcribed. */
  transcribeAll?: boolean;
  /** Streaming partial transcripts (`PIPELINE_PARTIAL_ASR`, D23): off | triggered | all. */
  partialAsr?: string;
  toxicityThreshold?: number;
  offensiveThreshold?: number;
  fusionMuteThreshold?: number;
  fusionMaskThreshold?: number;
  toxicMaskIgnoresEmotion?: boolean;
  /** Voice-activity engine: `webrtc`, `energy_adaptive` or `energy_fixed` (D21 backends). */
  vadEngine?: string;
}

export interface HealthState {
  isOnline: boolean;
  latencyMs: number | null;
  error: string | null;
  isChecking: boolean;
  /** False until the first check finished (avoids an "offline" flash on load). */
  hasChecked: boolean;
  /** /health `pipeline.ready`: every model loaded (null when unknown/offline). */
  modelsReady: boolean | null;
  /** /health `pipeline.mode`: "real" or "mock" (null when unknown/offline). */
  pipelineMode: string | null;
  /** /health `pipeline.config` (null when the backend does not report it). */
  engineConfig: EngineConfig | null;
}

const INITIAL: HealthState = {
  isOnline: false,
  latencyMs: null,
  error: null,
  isChecking: false,
  hasChecked: false,
  modelsReady: null,
  pipelineMode: null,
  engineConfig: null,
};

const num = (v: unknown) => (typeof v === 'number' ? v : undefined);
const str = (v: unknown) => (typeof v === 'string' ? v : undefined);

/** Snake_case /health `pipeline.config` → EngineConfig; null when absent. */
export function parseEngineConfig(raw: unknown): EngineConfig | null {
  if (!raw || typeof raw !== 'object') return null;
  const c = raw as Record<string, unknown>;
  return {
    toxicityModel: str(c.toxicity_model),
    asrFallback: str(c.asr_fallback),
    transcribeAll: typeof c.transcribe_all === 'boolean' ? c.transcribe_all : undefined,
    partialAsr: str(c.partial_asr),
    toxicityThreshold: num(c.toxicity_threshold),
    offensiveThreshold: num(c.offensive_threshold),
    fusionMuteThreshold: num(c.fusion_mute_threshold),
    fusionMaskThreshold: num(c.fusion_mask_threshold),
    toxicMaskIgnoresEmotion: typeof c.toxic_mask_ignores_emotion === 'boolean' ? c.toxic_mask_ignores_emotion : undefined,
    vadEngine: str(c.vad_engine),
  };
}

// ─── Shared poller ────────────────────────────────────────────────────────────
// One GET /health every 15 s for the whole app, however many components read it
// (Navbar, Console, Upload). Polling runs while at least one is mounted.

let state: HealthState = INITIAL;
let timer: ReturnType<typeof setInterval> | null = null;
let users = 0;
const listeners = new Set<() => void>();

function setState(next: HealthState) {
  state = next;
  listeners.forEach((l) => l());
}

async function check(): Promise<void> {
  setState({ ...state, isChecking: true });
  const result = await healthApi.check();

  if (result.success) {
    const pipeline = (result.data as { pipeline?: { ready?: boolean; mode?: string; config?: unknown } }).pipeline;
    setState({
      isOnline: true,
      latencyMs: result.data.latencyMs,
      error: null,
      isChecking: false,
      hasChecked: true,
      modelsReady: typeof pipeline?.ready === 'boolean' ? pipeline.ready : null,
      pipelineMode: pipeline?.mode ?? null,
      engineConfig: parseEngineConfig(pipeline?.config),
    });
  } else {
    setState({
      isOnline: false,
      latencyMs: null,
      error: result.error.message,
      isChecking: false,
      hasChecked: true,
      modelsReady: null,
      pipelineMode: null,
      engineConfig: null,
    });
  }
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function acquire() {
  users++;
  if (users === 1) {
    void check();
    timer = setInterval(() => void check(), POLL_INTERVAL_MS);
  }
  return () => {
    users--;
    if (users === 0 && timer) {
      clearInterval(timer);
      timer = null;
    }
  };
}

/**
 * useHealthCheck
 *
 * Backend reachability, latency and model readiness from GET /health,
 * polled every 15 seconds by one shared poller.
 */
export function useHealthCheck() {
  useEffect(acquire, []);
  const snapshot = useSyncExternalStore(subscribe, () => state);
  return { ...snapshot, recheck: check };
}

/** @internal — tests only. */
export function _resetHealthForTests() {
  state = INITIAL;
  users = 0;
  if (timer) clearInterval(timer);
  timer = null;
  listeners.clear();
}
