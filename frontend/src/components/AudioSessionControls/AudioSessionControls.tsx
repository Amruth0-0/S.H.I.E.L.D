import React from 'react';
import {
  Mic,
  MonitorSpeaker,
  Play,
  Pause,
  Square,
  AlertTriangle,
  Info,
} from 'lucide-react';
import { useAudioStreamContext } from '../../context/AudioStreamContext';
import { isTauri } from '../../services/nativeAudioBridge';
import { nativeErrorGuidance } from '../../services/audioDeviceGuidance';
import type { AudioSource, NativeAudioError, NativeAudioWarning } from '../../types';
import Loader from '../Loader';

interface AudioSessionControlsProps {
  /** Creates/reuses the backend session; capture starts only when it resolves true. */
  onSessionStart?: () => Promise<boolean>;
  onSessionStop?: () => Promise<void>;
}

const SOURCE_OPTIONS: { id: AudioSource; label: string; description: string; icon: React.ReactNode }[] = [
  {
    id: 'microphone',
    label: 'Microphone',
    description: 'Capture your microphone input',
    icon: <Mic className="h-4 w-4" />,
  },
  {
    id: 'system_audio',
    label: 'System Audio',
    description: 'Capture call / system audio (needs a virtual audio device)',
    icon: <MonitorSpeaker className="h-4 w-4" />,
  },
];

/**
 * AudioSessionControls
 *
 * Provides source selection (microphone / system audio), permission request,
 * and start / pause / stop controls for live audio capture.
 *
 * In Tauri context: delegates to the native IPC bridge.
 * In browser-dev mode: shows an informational banner explaining the limitation.
 */
const AudioSessionControls: React.FC<AudioSessionControlsProps> = ({
  onSessionStart,
  onSessionStop,
}) => {
  const [selectedSource, setSelectedSource] = React.useState<AudioSource>('microphone');
  const {
    status,
    isStreaming,
    audioSource,
    error,
    nativeError,
    warning,
    startStreaming,
    pauseStreaming,
    stopStreaming,
  } = useAudioStreamContext();

  const isRequesting = status === 'requesting';
  const isPaused = status === 'paused';
  const isError = status === 'error';

  const handleStart = async () => {
    // Never capture without a session: in Tauri the audio would still play
    // through the delay buffer, unmoderated.
    if (onSessionStart && !(await onSessionStart())) return;
    await startStreaming(selectedSource);
  };

  const handleStop = async () => {
    stopStreaming();
    await onSessionStop?.();
  };

  // ─── Browser dev mode notice ──────────────────────────────────────────────

  if (!isTauri()) {
    return (
      <div className="flex flex-col gap-3">
        <div className="flex items-start gap-2 rounded-lg border border-indigo-500/20 bg-indigo-950/20 px-4 py-3">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" aria-hidden="true" />
          <div>
            <p className="text-xs font-semibold text-indigo-300">Browser Dev Mode</p>
            <p className="mt-0.5 text-xs text-indigo-300/60">
              Native audio capture (mic + system-audio loopback) is only available in the
              packaged Tauri application. In dev mode, microphone audio streams via the
              browser Web Audio fallback.
            </p>
          </div>
        </div>

        <BrowserFallbackControls
          status={status}
          isStreaming={isStreaming}
          isRequesting={isRequesting}
          error={error}
          onStart={handleStart}
          onStop={handleStop}
        />
      </div>
    );
  }

  // ─── Tauri / native path ──────────────────────────────────────────────────

  return (
    <div className="flex flex-col gap-4">
      {/* Source Selector */}
      {!isStreaming && !isPaused && (
        <div className="flex flex-col gap-1">
          <p className="text-xs font-medium tracking-widest text-white/50">AUDIO SOURCE</p>
          <div className="flex flex-col gap-1">
            {SOURCE_OPTIONS.map((option) => (
              <button
                key={option.id}
                id={`source-${option.id}-button`}
                aria-pressed={selectedSource === option.id}
                onClick={() => setSelectedSource(option.id)}
                className={`flex items-center gap-3 rounded-lg border px-3 py-2.5 text-left transition-all ${
                  selectedSource === option.id
                    ? 'border-indigo-500/40 bg-indigo-500/10 text-indigo-300'
                    : 'border-white/8 bg-white/2 text-white/50 hover:border-white/15 hover:text-white/70'
                }`}
              >
                <span aria-hidden="true">{option.icon}</span>
                <div>
                  <p className="text-xs font-semibold">{option.label}</p>
                  <p className="text-xs opacity-60">{option.description}</p>
                </div>
                {selectedSource === option.id && (
                  <span className="ml-auto h-1.5 w-1.5 rounded-full bg-indigo-400" aria-hidden="true" />
                )}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Active Source Indicator */}
      {(isStreaming || isPaused) && (
        <div className="flex items-center gap-2 rounded-lg border border-white/8 bg-white/3 px-3 py-2">
          {audioSource === 'microphone' ? (
            <Mic className="h-4 w-4 text-indigo-400" />
          ) : (
            <MonitorSpeaker className="h-4 w-4 text-indigo-400" />
          )}
          <span className="text-xs font-medium text-white/60">
            {audioSource === 'microphone' ? 'Microphone' : 'System Audio'}
          </span>
          <span
            className={`ml-auto h-2 w-2 rounded-full ${
              isStreaming ? 'status-dot-live bg-emerald-400' : 'bg-amber-400'
            }`}
            aria-hidden="true"
          />
          <span className="text-xs text-white/50">
            {isStreaming ? 'Streaming' : 'Paused'}
          </span>
        </div>
      )}

      {/* Controls */}
      <div className="flex flex-col gap-2">
        {!isStreaming && !isPaused ? (
          <button
            id="start-session-button"
            onClick={handleStart}
            disabled={isRequesting}
            className="flex w-full items-center justify-center gap-2 rounded-md bg-indigo-600 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-500 disabled:opacity-50"
          >
            {isRequesting ? (
              <Loader size="sm" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            {isRequesting ? 'Requesting Permission…' : 'Start Session'}
          </button>
        ) : (
          <div className="flex gap-2">
            <button
              id={isPaused ? 'resume-session-button' : 'pause-session-button'}
              onClick={isPaused ? () => startStreaming(audioSource) : pauseStreaming}
              className="flex flex-1 items-center justify-center gap-2 rounded-md border border-white/12 py-2.5 text-sm font-semibold text-white/60 transition hover:border-white/25 hover:text-white/80"
            >
              {isPaused ? <Play className="h-4 w-4" /> : <Pause className="h-4 w-4" />}
              {/* Pausing stops moderation only: audio keeps playing, uncensored. */}
              {isPaused ? 'Resume moderation' : 'Pause moderation'}
            </button>
            <button
              id="stop-session-button"
              onClick={handleStop}
              className="flex flex-1 items-center justify-center gap-2 rounded-md bg-red-600/20 py-2.5 text-sm font-semibold text-red-400 ring-1 ring-red-500/30 transition hover:bg-red-600/30"
            >
              <Square className="h-4 w-4" />
              Stop
            </button>
          </div>
        )}
      </div>

      {/* Native Error */}
      {isError && nativeError && <NativeErrorBanner error={nativeError} />}

      {/* Non-fatal fallback (capture keeps running) */}
      {!isError && warning && <NativeWarningBanner warning={warning} />}
    </div>
  );
};

// ─── NativeErrorBanner ────────────────────────────────────────────────────────

const ERROR_TITLES: Record<NativeAudioError['code'], string> = {
  permission_denied: 'Audio permission denied',
  device_not_found: 'No microphone found',
  loopback_unavailable: 'System audio needs a virtual audio device',
  driver_not_installed: 'Virtual audio driver missing',
  capture_failed: 'Audio capture failed',
  tauri_unavailable: 'Native capture unavailable',
};

export function NativeErrorBanner({ error }: { error: NativeAudioError }) {
  // The shell's message already carries OS-specific steps; add ours only when
  // it does not (e.g. permission errors raised in the webview).
  const guidance = nativeErrorGuidance(error.code);
  const showGuidance = guidance && !error.message.includes(guidance);

  return (
    <div
      role="alert"
      className="flex flex-col gap-1.5 rounded-lg border border-red-500/25 bg-red-950/30 px-4 py-3"
    >
      <div className="flex items-center gap-2">
        <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
        <p className="text-xs font-semibold text-red-300">{ERROR_TITLES[error.code] ?? 'Audio error'}</p>
      </div>
      <p className="select-text pl-6 text-xs text-red-300/80">{error.message}</p>
      {showGuidance && <p className="select-text pl-6 text-xs text-white/60">{guidance}</p>}
    </div>
  );
}

const WARNING_TITLES: Record<NativeAudioWarning['code'], string> = {
  loopback_fallback: 'Capturing your default input, not system audio',
  output_device_missing: 'Intercepted Audio Output not found',
  playback_loop_guard: 'Censored playback is off',
  no_output_device: 'No audio output device',
};

export function NativeWarningBanner({ warning }: { warning: NativeAudioWarning }) {
  return (
    <div
      role="status"
      className="flex flex-col gap-1.5 rounded-lg border border-amber-500/25 bg-amber-950/20 px-4 py-3"
    >
      <div className="flex items-center gap-2">
        <Info className="h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
        <p className="text-xs font-semibold text-amber-300">
          {WARNING_TITLES[warning.code] ?? 'Audio routing warning'}
        </p>
      </div>
      <p className="select-text pl-6 text-xs text-amber-200/70">{warning.message}</p>
    </div>
  );
}

// ─── Browser Fallback Controls (visible in browser dev mode) ─────────────────

function BrowserFallbackControls({
  status,
  isStreaming,
  isRequesting,
  error,
  onStart,
  onStop,
}: {
  status: string;
  isStreaming: boolean;
  isRequesting: boolean;
  error: string | null;
  onStart: () => void;
  onStop: () => void;
}) {
  return (
    <div className="flex flex-col gap-2">
      {isStreaming ? (
        <button
          id="stop-capture-button"
          onClick={onStop}
          className="flex w-full items-center justify-center gap-2 rounded-md bg-red-600/20 py-2.5 text-sm font-semibold text-red-400 ring-1 ring-red-500/30 transition hover:bg-red-600/30"
        >
          <Square className="h-4 w-4" />
          Stop Capture
        </button>
      ) : (
        <button
          id="start-capture-button"
          onClick={onStart}
          disabled={isRequesting}
          className="flex w-full items-center justify-center gap-2 rounded-md bg-indigo-600 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-500 disabled:opacity-50"
        >
          {isRequesting ? <Loader size="sm" /> : <Mic className="h-4 w-4" />}
          {isRequesting ? 'Requesting Mic…' : 'Start Capture (Browser)'}
        </button>
      )}

      {error && (
        <p className="text-xs text-red-400">{error}</p>
      )}

      <p className="text-xs text-white/50">
        ○{' '}
        {status === 'streaming'
          ? 'Streaming via browser mic…'
          : status === 'requesting'
            ? 'Requesting mic permission…'
            : status === 'paused'
              ? 'Paused.'
              : 'Idle.'}
      </p>
    </div>
  );
}

export default AudioSessionControls;
