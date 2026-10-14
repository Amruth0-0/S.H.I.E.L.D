import { useEffect, useSyncExternalStore } from 'react';
import { healthApi } from '../services/api.service';

const POLL_INTERVAL_MS = 15_000;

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
}

const INITIAL: HealthState = {
  isOnline: false,
  latencyMs: null,
  error: null,
  isChecking: false,
  hasChecked: false,
  modelsReady: null,
  pipelineMode: null,
};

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
    const pipeline = (result.data as { pipeline?: { ready?: boolean; mode?: string } }).pipeline;
    setState({
      isOnline: true,
      latencyMs: result.data.latencyMs,
      error: null,
      isChecking: false,
      hasChecked: true,
      modelsReady: typeof pipeline?.ready === 'boolean' ? pipeline.ready : null,
      pipelineMode: pipeline?.mode ?? null,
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
