import { useMemo } from 'react';
import { useAudioStreamContext } from '../context/AudioStreamContext';
import { useDemoContext } from '../context/DemoContext';
import { useSessionContext } from '../context/SessionContext';
import { isTauri } from '../services/nativeAudioBridge';
import { loadPlaybackPrefs } from '../services/playbackConfig';
import { protectionStatus, type ProtectionStatus } from '../utils/protectionStatus';
import { useHealthCheck } from './useHealthCheck';
import { useWebSocket } from './useWebSocket';

/** Live protection status for the Console, plus a retry for the connection. */
export function useProtectionStatus(): ProtectionStatus & { retry: () => void } {
  const { isDemoMode } = useDemoContext();
  const health = useHealthCheck();
  const { connectionStatus, gaveUp, serverError, retry: retryWs } = useWebSocket();
  const { activeSession, error: sessionError } = useSessionContext();
  const capture = useAudioStreamContext();
  // Read once per mount: Settings (where they change) is another page.
  const prefs = useMemo(loadPlaybackPrefs, []);

  const status = protectionStatus({
    isDemoMode,
    healthChecked: health.hasChecked,
    backendOnline: health.isOnline,
    modelsReady: health.modelsReady,
    wsStatus: connectionStatus,
    wsGaveUp: gaveUp,
    wsServerError: serverError?.message ?? null,
    hasSession: !!activeSession,
    sessionError,
    captureStatus: capture.status,
    captureError: capture.error,
    isTauri: isTauri(),
    interceptEnabled: prefs.interceptEnabled,
    delaySeconds: prefs.delaySeconds,
    substitutionMode: prefs.substitutionMode,
  });

  const retry = () => {
    void health.recheck();
    retryWs();
  };

  return { ...status, retry };
}
