/**
 * useAudioStream
 *
 * Unified audio capture hook. Delegates to:
 *   - useNativeAudio (Tauri IPC path) when running inside the Tauri shell
 *   - Browser getUserMedia + Web Audio as a dev-mode fallback, framed as
 *     16 kHz i16 PCM with a seq header (see services/pcmFramer.ts)
 *
 * All callers should use this hook rather than useNativeAudio directly,
 * so that the rest of the UI remains context-agnostic.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { wsService } from '../services/websocket.service';
import { isTauri } from '../services/nativeAudioBridge';
import { useNativeAudio } from './useNativeAudio';
import { PcmFramer, SEQ_HEADER_BYTES } from '../services/pcmFramer';
import { pcm16Rms, publishLevel, resetLevel } from '../services/inputLevel';
import type { AudioSource, NativeAudioError, NativeAudioWarning } from '../types';

type AudioStreamStatus = 'idle' | 'requesting' | 'streaming' | 'paused' | 'error';

export interface UseAudioStreamReturn {
  status: AudioStreamStatus;
  isStreaming: boolean;
  audioSource: AudioSource;
  error: string | null;
  /** Structured native-shell error (Tauri only), for code-specific guidance. */
  nativeError: NativeAudioError | null;
  /** Non-fatal native-shell fallback (Tauri only); capture keeps running. */
  warning: NativeAudioWarning | null;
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
      nativeError: nativeAudio.nativeError,
      warning: nativeAudio.nativeWarning,
      startStreaming: async (source: AudioSource = 'microphone') => {
        let perm = nativeAudio.permissionState;
        if (perm !== 'granted') {
          perm = await nativeAudio.requestPermission(source);
        }
        if (perm === 'granted') {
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
//
// Captures the mic with Web Audio (not MediaRecorder, whose webm output the
// backend cannot read) and sends the same frames the native shell does:
// [uint32 LE seq][250 ms 16 kHz mono i16 PCM], seq 0-based and monotonic.

/** Input block size for the ScriptProcessorNode (~85 ms at 48 kHz). */
const PROCESSOR_BLOCK = 4096;

function useBrowserAudioStream(): UseAudioStreamReturn {
  const [status, setStatus] = useState<AudioStreamStatus>('idle');
  const [error, setError] = useState<string | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const contextRef = useRef<AudioContext | null>(null);

  const startStreaming = useCallback(async (_source?: AudioSource) => {
    if (status === 'streaming') return;
    if (status === 'paused' && contextRef.current) {
      await contextRef.current.resume();
      setStatus('streaming');
      return;
    }
    setError(null);
    setStatus('requesting');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false },
      });
      streamRef.current = stream;

      const ctx = new AudioContext();
      contextRef.current = ctx;

      // One framer (one seq counter) per capture session. Frames produced
      // while the socket is down still consume a seq, so the backend sees
      // the gap as dropped frames, exactly like the native path.
      const framer = new PcmFramer(ctx.sampleRate, (frame) => {
        publishLevel(pcm16Rms(new Uint8Array(frame, SEQ_HEADER_BYTES)));
        if (wsService.status === 'connected') wsService.sendBinary(frame);
      });

      const sourceNode = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(PROCESSOR_BLOCK, 1, 1);
      processor.onaudioprocess = (event) => {
        framer.push(event.inputBuffer.getChannelData(0));
      };
      // The processor only runs while connected to the destination; route it
      // through a muted gain so the mic is not played back.
      const mute = ctx.createGain();
      mute.gain.value = 0;
      sourceNode.connect(processor);
      processor.connect(mute);
      mute.connect(ctx.destination);

      setStatus('streaming');
    } catch (err) {
      setError(browserCaptureErrorMessage(err));
      setStatus('error');
    }
  }, [status]);

  const pauseStreaming = useCallback(() => {
    // Suspending the context stops capture entirely, so no frames (and no
    // seqs) are produced while paused — a pause is not a drop.
    if (contextRef.current?.state === 'running') {
      void contextRef.current.suspend();
      setStatus('paused');
    }
  }, []);

  const stopStreaming = useCallback(() => {
    void contextRef.current?.close().catch(() => undefined);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    contextRef.current = null;
    streamRef.current = null;
    resetLevel();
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
    nativeError: null,
    warning: null,
    startStreaming,
    pauseStreaming,
    stopStreaming,
  };
}

/** Actionable text for a getUserMedia / AudioContext failure in the browser fallback. */
export function browserCaptureErrorMessage(err: unknown): string {
  const name = err instanceof DOMException || err instanceof Error ? err.name : '';
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Microphone permission denied. Click the lock icon in the address bar, allow the microphone, then press Start again.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No microphone was found. Plug one in (or enable it in your OS sound settings), then press Start again.';
    case 'NotReadableError':
    case 'AbortError':
      return 'The microphone is busy or blocked by the OS. Close other apps using it, then press Start again.';
    default:
      return 'Could not start microphone capture in the browser. Use the desktop app (npm run tauri:dev) for native capture.';
  }
}
