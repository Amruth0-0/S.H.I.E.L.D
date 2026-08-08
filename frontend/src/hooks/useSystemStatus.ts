import { useCallback, useEffect, useRef, useState } from 'react';
import { healthApi } from '../services/api.service';
import { wsService } from '../services/websocket.service';
import type { SystemServiceState } from '../types';

const POLL_INTERVAL_MS = 10_000;

/**
 * useSystemStatus
 *
 * Aggregates health state for all S.H.I.E.L.D. services:
 *   - Backend REST API (polled via GET /health)
 *   - WebSocket connection (live status from wsService)
 *   - ML model loading status (returned by GET /health when backend is ready)
 *
 * Returns a list of SystemServiceState objects, one per service.
 */
export function useSystemStatus() {
  const [services, setServices] = useState<SystemServiceState[]>([
    { name: 'backend',        label: 'Backend API',        status: 'loading' },
    { name: 'websocket',      label: 'WebSocket',          status: 'loading' },
    { name: 'ser_model',      label: 'SER Model',          status: 'loading' },
    { name: 'asr_model',      label: 'ASR (Whisper)',       status: 'loading' },
    { name: 'toxicity_model', label: 'Toxicity Classifier', status: 'loading' },
  ]);

  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const pollHealth = useCallback(async () => {
    const result = await healthApi.check();

    setServices((prev) => {
      const next = [...prev];

      // Backend
      const backendIdx = next.findIndex((s) => s.name === 'backend');
      if (backendIdx !== -1) {
        next[backendIdx] = {
          ...next[backendIdx],
          status: result.success ? 'online' : 'offline',
          latencyMs: result.success ? result.data.latencyMs : undefined,
          detail: result.success
            ? `v${(result.data as Record<string, unknown>)['version'] ?? '—'}`
            : result.error.message,
        };
      }

      // ML models — backend returns their status in /health when available
      if (result.success) {
        const healthData = result.data as Record<string, unknown>;
        const models = healthData['models'] as Record<string, string> | undefined;

        const modelMap: Record<string, 'ser_model' | 'asr_model' | 'toxicity_model'> = {
          ser: 'ser_model',
          asr: 'asr_model',
          toxicity: 'toxicity_model',
        };

        for (const [key, serviceName] of Object.entries(modelMap)) {
          const idx = next.findIndex((s) => s.name === serviceName);
          if (idx !== -1) {
            const modelStatus = models?.[key];
            next[idx] = {
              ...next[idx],
              status:
                modelStatus === 'ready'
                  ? 'online'
                  : modelStatus === 'loading'
                    ? 'loading'
                    : modelStatus === 'error'
                      ? 'offline'
                      : 'degraded',
              detail: modelStatus ?? 'unknown',
            };
          }
        }
      } else {
        // Backend offline → mark all models as degraded
        (['ser_model', 'asr_model', 'toxicity_model'] as const).forEach((name) => {
          const idx = next.findIndex((s) => s.name === name);
          if (idx !== -1) next[idx] = { ...next[idx], status: 'degraded', detail: 'Backend offline' };
        });
      }

      return next;
    });
  }, []);

  // Mirror live WebSocket status
  useEffect(() => {
    const updateWs = (status: string) => {
      setServices((prev) =>
        prev.map((s) =>
          s.name === 'websocket'
            ? {
                ...s,
                status:
                  status === 'connected'
                    ? 'online'
                    : status === 'connecting'
                      ? 'loading'
                      : status === 'error'
                        ? 'offline'
                        : 'offline',
                detail: status,
              }
            : s,
        ),
      );
    };

    // Set initial WS status
    updateWs(wsService.status);
    return wsService.onStatusChange(updateWs);
  }, []);

  useEffect(() => {
    pollHealth();
    intervalRef.current = setInterval(pollHealth, POLL_INTERVAL_MS);
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [pollHealth]);

  const allOnline = services.every((s) => s.status === 'online');
  const anyOffline = services.some((s) => s.status === 'offline');

  return { services, allOnline, anyOffline, refresh: pollHealth };
}
