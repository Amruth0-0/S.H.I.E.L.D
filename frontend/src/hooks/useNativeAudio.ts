import { useCallback, useEffect, useRef, useState } from 'react';
import { nativeAudioBridge, isTauri } from '../services/nativeAudioBridge';
import { pcm16Rms, publishLevel, resetLevel } from '../services/inputLevel';
import { wsService } from '../services/websocket.service';
import {
  recordCaptureTimestamp,
  startChunkDecisionBridge,
} from '../services/chunkDecisionBridge';
import { applyPlaybackConfig, loadOutputDevice, loadPlaybackPrefs } from '../services/playbackConfig';
import type {
  AudioSource,
  NativeAudioError,
  NativeAudioWarning,
  NativePermissionState,
} from '../types';
import { nativeErrorGuidance } from '../services/audioDeviceGuidance';

type NativeAudioStatus =
  | 'idle'
  | 'requesting_permission'
  | 'capturing'
  | 'paused'
  | 'error';

interface UseNativeAudioReturn {
  status: NativeAudioStatus;
  isCapturing: boolean;
  permissionState: NativePermissionState;
  audioSource: AudioSource;
  nativeError: NativeAudioError | null;
  /** Latest non-fatal fallback from the shell (capture keeps running). */
  nativeWarning: NativeAudioWarning | null;
  requestPermission: (source: AudioSource) => Promise<NativePermissionState>;
  startCapture: (source: AudioSource) => Promise<void>;
  pauseCapture: () => void;
  stopCapture: () => Promise<void>;
}

/**
 * useNativeAudio
 *
 * Manages native audio capture via the Tauri IPC bridge.
 * Forwards received PCM audio chunks directly to the WebSocket backend
 * at the 250ms chunk cadence defined by the native shell.
 *
 * In browser-dev mode (no Tauri), surfaces a clear unavailability error
 * so the UI can degrade gracefully without crashing.
 */
export function useNativeAudio(): UseNativeAudioReturn {
  const [status, setStatus] = useState<NativeAudioStatus>('idle');
  const [permissionState, setPermissionState] =
    useState<NativePermissionState>('unknown');
  const [audioSource, setAudioSource] = useState<AudioSource>('microphone');
  const [nativeError, setNativeError] = useState<NativeAudioError | null>(null);
  const [nativeWarning, setNativeWarning] = useState<NativeAudioWarning | null>(null);

  // Track whether we're paused in-memory (native shell keeps capturing;
  // we just stop forwarding chunks to the WebSocket).
  const isPausedRef = useRef(false);
  // Disconnects the WebSocket → native-shell decision bridge.
  const decisionBridgeRef = useRef<(() => void) | null>(null);

  // ─── Cleanup on unmount ─────────────────────────────────────────────────

  useEffect(() => {
    return () => {
      decisionBridgeRef.current?.();
      nativeAudioBridge.stopCapture().catch(() => {});
    };
  }, []);

  // ─── Request Permission ─────────────────────────────────────────────────

  const requestPermission = useCallback(async (source: AudioSource): Promise<NativePermissionState> => {
    setStatus('requesting_permission');
    setNativeError(null);

    const state = await nativeAudioBridge.requestPermission(source);
    setPermissionState(state);

    if (state === 'granted') {
      setStatus('idle');
    } else if (state === 'denied') {
      setNativeError({
        code: 'permission_denied',
        message:
          source === 'microphone'
            ? `Microphone permission denied. ${nativeErrorGuidance('permission_denied')}`
            : 'System audio permission denied. On macOS, allow S.H.I.E.L.D. under System Settings → ' +
              'Privacy & Security → Screen & System Audio Recording, then press Start again.',
      });
      setStatus('error');
    } else if (state === 'unavailable') {
      setNativeError({
        code: 'tauri_unavailable',
        message:
          'Native audio capture is only available in the S.H.I.E.L.D. desktop app. ' +
          nativeErrorGuidance('tauri_unavailable'),
      });
      setStatus('error');
    }
    return state;
  }, []);

  // ─── Start Capture ──────────────────────────────────────────────────────

  const startCapture = useCallback(async (source: AudioSource) => {
    setStatus('capturing');
    setAudioSource(source);
    setNativeError(null);
    setNativeWarning(null);
    isPausedRef.current = false;
    decisionBridgeRef.current?.();
    decisionBridgeRef.current = startChunkDecisionBridge();
    // Make sure the shell runs with the saved delay/intercept settings.
    await applyPlaybackConfig(loadPlaybackPrefs()).catch((err) =>
      console.warn('[useNativeAudio] set_playback_config failed:', err),
    );

    await nativeAudioBridge.startCapture(
      source,
      // onChunk — forward PCM bytes to WebSocket
      (chunk) => {
        // The chunk is in the shell's delay buffer whether or not we
        // forward it, so always record its capture time.
        recordCaptureTimestamp(chunk.seq, chunk.capture_ts);
        const pcm = new Uint8Array(chunk.data);
        publishLevel(pcm16Rms(pcm));
        if (isPausedRef.current) return;
        if (wsService.status === 'connected') {
          // Binary frame = [uint32 LE seq][PCM payload] (see backend wire contract)
          const buf = new ArrayBuffer(4 + pcm.byteLength);
          new DataView(buf).setUint32(0, chunk.seq >>> 0, true);
          new Uint8Array(buf, 4).set(pcm);
          wsService.sendBinary(buf);
        }
      },
      // onError — surface native error in UI
      (error) => {
        setNativeError(error);
        setStatus('error');
      },
      // Where intercepted audio plays ('' = system default output).
      loadOutputDevice(),
      // onWarning — capture runs, but the user should fix their routing
      setNativeWarning,
    );
  }, []);

  // ─── Pause (client-side only) ────────────────────────────────────────────

  const pauseCapture = useCallback(() => {
    if (status !== 'capturing') return;
    isPausedRef.current = true;
    setStatus('paused');
  }, [status]);

  // ─── Resume is implicit — calling startCapture again resumes ─────────────

  // ─── Stop ────────────────────────────────────────────────────────────────

  const stopCapture = useCallback(async () => {
    await nativeAudioBridge.stopCapture();
    decisionBridgeRef.current?.();
    decisionBridgeRef.current = null;
    isPausedRef.current = false;
    resetLevel();
    setStatus('idle');
    setNativeError(null);
    setNativeWarning(null);
  }, []);

  return {
    status,
    isCapturing: status === 'capturing',
    permissionState,
    audioSource,
    nativeError,
    nativeWarning,
    requestPermission,
    startCapture,
    pauseCapture,
    stopCapture,
  };
}

// ─── Browser-fallback flag export ─────────────────────────────────────────────

/**
 * Returns true when native audio capture is expected to be available.
 * Components use this to show/hide native-only UI elements.
 */
export { isTauri };
