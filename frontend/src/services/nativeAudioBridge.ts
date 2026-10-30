/**
 * nativeAudioBridge.ts
 *
 * Typed abstraction over the Tauri IPC bridge for native audio capture.
 *
 * The Native Shell module (src-tauri/) owns raw audio capture (mic and
 * system-audio loopback). This service is the frontend's contract with it.
 *
 * In the Tauri webview, calls are forwarded to real Tauri commands.
 * In plain-browser dev mode (no window.__TAURI__), a no-op stub is used so
 * the rest of the UI does not crash.
 *
 * Expected Tauri commands (defined in the native shell):
 *   - request_audio_permission(source: AudioSource) → NativePermissionState
 *   - start_audio_capture(source: AudioSource, outputDevice?: string) → void
 *   - stop_audio_capture()                           → void
 *   - get_audio_devices()                            → string[]
 *   - get_output_devices()                           → string[]
 *   - register_moderation_decision / set_playback_config — see
 *     chunkDecisionBridge.ts and playbackConfig.ts
 *
 * Expected Tauri events emitted by the native shell:
 *   - audio_chunk   → AudioChunkPayload
 *   - capture_error   → { code: NativeAudioErrorCode, message: string }
 *   - capture_warning → { code: NativeAudioWarningCode, message: string }
 *
 * A start failure rejects start_audio_capture with "<code>: <message>"
 * (see audioDeviceGuidance.parseNativeError).
 */

import type {
  AudioSource,
  NativeAudioError,
  NativeAudioErrorCode,
  NativeAudioWarning,
  NativePermissionState,
} from '../types';
import { parseNativeError } from '../utils/audioDeviceGuidance';

// ─── Tauri Detection ─────────────────────────────────────────────────────────

/**
 * Returns true when the app is running inside the Tauri webview.
 * Safe to call at any point — does not throw in browser contexts.
 */
export function isTauri(): boolean {
  return typeof window !== 'undefined' && ('__TAURI_INTERNALS__' in window || '__TAURI__' in window);
}

// ─── Tauri API lazy imports ───────────────────────────────────────────────────

// We dynamically import the Tauri API so the bundle still resolves cleanly
// in plain-browser dev mode where the package stubs are not injected.
async function tauriInvoke<T>(command: string, args?: Record<string, unknown>): Promise<T> {
  const { invoke } = await import('@tauri-apps/api/core');
  return invoke<T>(command, args);
}

type UnlistenFn = () => void;

async function tauriListen<T>(
  event: string,
  callback: (payload: T) => void,
): Promise<UnlistenFn> {
  const { listen } = await import('@tauri-apps/api/event');
  return listen<T>(event, (e) => callback(e.payload));
}

// ─── Chunk Payload Shape ─────────────────────────────────────────────────────

export interface AudioChunkPayload {
  data: number[];       // raw PCM bytes as an array (matches Tauri serialization)
  timestamp: string;    // Unix seconds (legacy string form)
  source: AudioSource;
  seq: number;          // 0-based shell slot index == DelayBuffer slot (never rewound)
  capture_ts: number;   // Unix seconds (ms precision) the chunk entered the delay buffer
}

// ─── Callback Types ───────────────────────────────────────────────────────────

type ChunkCallback = (chunk: AudioChunkPayload) => void;
type ErrorCallback = (error: NativeAudioError) => void;
type WarningCallback = (warning: NativeAudioWarning) => void;

// ─── NativeAudioBridge Class ─────────────────────────────────────────────────

class NativeAudioBridge {
  private _unlistenChunk: UnlistenFn | null = null;
  private _unlistenError: UnlistenFn | null = null;
  private _unlistenWarning: UnlistenFn | null = null;
  private _onChunk: ChunkCallback | null = null;
  private _onError: ErrorCallback | null = null;
  private _onWarning: WarningCallback | null = null;
  private _isCapturing = false;

  // ─── Permission ────────────────────────────────────────────────────────────

  /**
   * Request capture permission from the native shell.
   *
   * On macOS: prompts for microphone permission via TCC.
   * For system_audio: prompts for screen-recording / loopback permission.
   */
  async requestPermission(source: AudioSource): Promise<NativePermissionState> {
    if (!isTauri()) {
      console.warn('[NativeAudioBridge] Not in Tauri context — returning stub permission.');
      return 'unavailable';
    }
    try {
      return await tauriInvoke<NativePermissionState>('request_audio_permission', { source });
    } catch (err) {
      console.error('[NativeAudioBridge] requestPermission error:', err);
      return 'denied';
    }
  }

  // ─── Capture Lifecycle ────────────────────────────────────────────────────

  /**
   * Start native audio capture.
   *
   * Registers IPC event listeners for audio_chunk and capture_error, then
   * invokes the start_audio_capture Tauri command.
   *
   * `outputDevice` names where intercepted audio is played (see
   * getOutputDevices); omitted or blank = the system default output.
   * `onWarning` receives non-fatal fallbacks (capture keeps running).
   */
  async startCapture(
    source: AudioSource,
    onChunk: ChunkCallback,
    onError: ErrorCallback,
    outputDevice?: string,
    onWarning?: WarningCallback,
  ): Promise<void> {
    if (!isTauri()) {
      onError({
        code: 'tauri_unavailable',
        message:
          'Running in browser mode — native audio capture is unavailable. ' +
          'Launch the app via Tauri for full functionality.',
      });
      return;
    }

    if (this._isCapturing) {
      await this.stopCapture();
    }

    this._onChunk = onChunk;
    this._onError = onError;
    this._onWarning = onWarning ?? null;

    try {
      // Subscribe to native events first, then start capture
      this._unlistenChunk = await tauriListen<AudioChunkPayload>(
        'audio_chunk',
        (payload) => this._onChunk?.(payload),
      );

      this._unlistenError = await tauriListen<{ code: NativeAudioErrorCode; message: string }>(
        'capture_error',
        ({ code, message }) => this._onError?.({ code, message }),
      );

      this._unlistenWarning = await tauriListen<NativeAudioWarning>(
        'capture_warning',
        ({ code, message }) => this._onWarning?.({ code, message }),
      );

      await tauriInvoke('start_audio_capture', { source, outputDevice: outputDevice || null });
      this._isCapturing = true;
    } catch (err) {
      this._cleanup();
      // The shell rejects with "<code>: <actionable message>".
      onError(parseNativeError(err));
    }
  }

  /**
   * Stop capture and remove all IPC event listeners.
   */
  async stopCapture(): Promise<void> {
    if (!isTauri()) return;
    try {
      await tauriInvoke('stop_audio_capture');
    } catch (err) {
      console.warn('[NativeAudioBridge] stopCapture warning:', err);
    } finally {
      this._cleanup();
    }
  }

  // ─── Device Enumeration ───────────────────────────────────────────────────

  /**
   * Returns available audio device names from the native layer.
   * Returns an empty array in browser-dev mode.
   */
  async getAudioDevices(): Promise<string[]> {
    if (!isTauri()) return [];
    try {
      return await tauriInvoke<string[]>('get_audio_devices');
    } catch {
      return [];
    }
  }

  /**
   * Returns available audio output device names (where intercepted audio
   * can be played). Returns an empty array in browser-dev mode.
   */
  async getOutputDevices(): Promise<string[]> {
    if (!isTauri()) return [];
    try {
      return await tauriInvoke<string[]>('get_output_devices');
    } catch {
      return [];
    }
  }

  get isCapturing(): boolean {
    return this._isCapturing;
  }

  // ─── Private ─────────────────────────────────────────────────────────────

  private _cleanup(): void {
    this._unlistenChunk?.();
    this._unlistenError?.();
    this._unlistenWarning?.();
    this._unlistenChunk = null;
    this._unlistenError = null;
    this._unlistenWarning = null;
    this._onChunk = null;
    this._onError = null;
    this._onWarning = null;
    this._isCapturing = false;
  }
}

// Export as a singleton — all hooks share the same bridge instance.
export const nativeAudioBridge = new NativeAudioBridge();
