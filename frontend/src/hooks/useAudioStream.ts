/**
 * useAudioStream
 *
 * Unified audio capture hook. Delegates to:
 *   - useNativeAudio (Tauri IPC path) when running inside the Tauri shell
 *   - Browser getUserMedia / MediaRecorder as a dev-mode fallback
 *
 * All callers should use this hook rather than useNativeAudio directly,
 * so that the rest of the UI remains context-agnostic.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { wsService } from '../services/websocket.service';
import { isTauri } from '../services/nativeAudioBridge';
import { useNativeAudio } from './useNativeAudio';
import type { AudioSource } from '../types';

const CHUNK_SIZE_MS = 250; // milliseconds per audio chunk — matches native shell contract

type AudioStreamStatus = 'idle' | 'requesting' | 'streaming' | 'paused' | 'error';

export interface UseAudioStreamReturn {
  status: AudioStreamStatus;
  isStreaming: boolean;
  audioSource: AudioSource;
  error: string | null;
  startStreaming: (source?: AudioSource) => Promise<void>;
  pauseStreaming: () => void;
  stopStreaming: () => void;
}

export function useAudioStream(): UseAudioStreamReturn {
  const nativeAudio = useNativeAudio();

  // ─── Tauri path ──────────────────────────────────────────────────────────
  if (isTauri()) {
    // Map native status to the common AudioStreamStatus shape
    const statusMap: Record<typeof nativeAudio.status, AudioStreamStatus> = {
      idle: 'idle',
      requesting_permission: 'requesting',
      capturing: 'streaming',
      paused: 'paused',
      error: 'error',
    };

    return {
      status: statusMap[nativeAudio.status],
      isStreaming: nativeAudio.isCapturing,
      audioSource: nativeAudio.audioSource,
      error: nativeAudio.nativeError?.message ?? null,
      startStreaming: async (source: AudioSource = 'microphone') => {
        // Ensure permission is granted before starting
        if (nativeAudio.permissionState !== 'granted') {
          await nativeAudio.requestPermission(source);
        }
        if (nativeAudio.permissionState === 'granted') {
          await nativeAudio.startCapture(source);
        }
      },
      pauseStreaming: nativeAudio.pauseCapture,
      stopStreaming: () => { nativeAudio.stopCapture(); },
    };
  }

  // ─── Browser fallback (dev-mode only) ────────────────────────────────────
  // eslint-disable-next-line react-hooks/rules-of-hooks -- intentional: isTauri() is constant per process
  return useBrowserAudioStream();
}

// ─── Browser fallback implementation ─────────────────────────────────────────

function useBrowserAudioStream(): UseAudioStreamReturn {
  const [status, setStatus] = useState<AudioStreamStatus>('idle');
  const [error, setError] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const startStreaming = useCallback(async (_source?: AudioSource) => {
    if (status === 'streaming') return;
    setError(null);
    setStatus('requesting');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (event: BlobEvent) => {
        if (event.data.size > 0 && wsService.status === 'connected') {
          wsService.sendBinary(event.data);
        }
      };

      recorder.onerror = () => {
        setStatus('error');
        setError('Recording error occurred.');
      };

      recorder.start(CHUNK_SIZE_MS);
      setStatus('streaming');
    } catch (err) {
      if (err instanceof DOMException && err.name === 'NotAllowedError') {
        setError('Microphone permission denied. Please allow access and try again.');
      } else {
        setError('Failed to start audio capture.');
      }
      setStatus('error');
    }
  }, [status]);

  const pauseStreaming = useCallback(() => {
    if (mediaRecorderRef.current?.state === 'recording') {
      mediaRecorderRef.current.pause();
      setStatus('paused');
    }
  }, []);

  const stopStreaming = useCallback(() => {
    if (mediaRecorderRef.current?.state !== 'inactive') {
      mediaRecorderRef.current?.stop();
    }
    streamRef.current?.getTracks().forEach((track) => track.stop());
    mediaRecorderRef.current = null;
    streamRef.current = null;
    setStatus('idle');
  }, []);

  useEffect(() => {
    return () => { stopStreaming(); };
  }, [stopStreaming]);

  return {
    status,
    isStreaming: status === 'streaming',
    audioSource: 'microphone',
    error,
    startStreaming,
    pauseStreaming,
    stopStreaming,
  };
}
