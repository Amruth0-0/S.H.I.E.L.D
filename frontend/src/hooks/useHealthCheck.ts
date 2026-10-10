import { useCallback, useEffect, useRef, useState } from 'react';
import { healthApi } from '../services/api.service';

const POLL_INTERVAL_MS = 15_000;

interface HealthState {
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

/**
 * useHealthCheck
 *
 * Polls GET /health every 15 seconds.
 * Exposes online status and round-trip latency for display in the Navbar.
 */
export function useHealthCheck() {
  const [state, setState] = useState<HealthState>({
    isOnline: false,
    latencyMs: null,
    error: null,
    isChecking: false,
    hasChecked: false,
    modelsReady: null,
    pipelineMode: null,
  });

  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const check = useCallback(async () => {
    setState((prev) => ({ ...prev, isChecking: true }));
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
  }, []);

  useEffect(() => {
    check();
    intervalRef.current = setInterval(check, POLL_INTERVAL_MS);
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [check]);

  return { ...state, recheck: check };
}
