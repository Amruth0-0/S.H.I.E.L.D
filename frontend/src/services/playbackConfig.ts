/**
 * playbackConfig.ts
 *
 * Delay-buffer / live-intercept preferences: persisted in localStorage by
 * the Settings page and applied to the native shell via the
 * `set_playback_config` IPC command (on save, and before every capture
 * start so the shell always runs with the saved values).
 */

import { isTauri } from './nativeAudioBridge';

export type SubstitutionMode = 'silence' | 'beep';

export interface PlaybackPrefs {
  /** Delay window in seconds (shell accepts 0.25–10). */
  delaySeconds: number;
  /** false = bypass the buffer, no pre-playback intercept. */
  interceptEnabled: boolean;
  /** What a `mask` decision plays instead of the flagged audio (`mute` is always silence). */
  substitutionMode: SubstitutionMode;
}

const KEYS = {
  delaySeconds: 'shield_delay_seconds',
  interceptMode: 'shield_intercept_mode',
  interceptEnabled: 'shield_enable_intercept',
  outputDevice: 'shield_output_device',
} as const;

export const DEFAULT_PLAYBACK_PREFS: PlaybackPrefs = {
  delaySeconds: 2.0,
  interceptEnabled: true,
  substitutionMode: 'silence',
};

export function loadPlaybackPrefs(): PlaybackPrefs {
  const delay = parseFloat(localStorage.getItem(KEYS.delaySeconds) ?? '');
  return {
    delaySeconds: Number.isFinite(delay) ? delay : DEFAULT_PLAYBACK_PREFS.delaySeconds,
    interceptEnabled: localStorage.getItem(KEYS.interceptEnabled) !== 'false',
    substitutionMode: localStorage.getItem(KEYS.interceptMode) === 'beep' ? 'beep' : 'silence',
  };
}

export function savePlaybackPrefs(prefs: PlaybackPrefs): void {
  localStorage.setItem(KEYS.delaySeconds, String(prefs.delaySeconds));
  localStorage.setItem(KEYS.interceptMode, prefs.substitutionMode);
  localStorage.setItem(KEYS.interceptEnabled, String(prefs.interceptEnabled));
}

/**
 * Output device for intercepted playback ('' = the system default output).
 * Choosing the `shield_out` virtual sink (scripts/setup_virtual_sink.sh) lets
 * a call app use its monitor as a microphone. Applied when capture starts.
 */
export function loadOutputDevice(): string {
  return localStorage.getItem(KEYS.outputDevice) ?? '';
}

export function saveOutputDevice(name: string): void {
  if (name) localStorage.setItem(KEYS.outputDevice, name);
  else localStorage.removeItem(KEYS.outputDevice);
}

/**
 * Push `prefs` to the native shell. Resolves `false` outside Tauri (nothing
 * to configure); rejects with the shell's message if it refuses the values.
 */
export async function applyPlaybackConfig(prefs: PlaybackPrefs): Promise<boolean> {
  if (!isTauri()) return false;
  const { invoke } = await import('@tauri-apps/api/core');
  await invoke('set_playback_config', {
    delaySeconds: prefs.delaySeconds,
    interceptEnabled: prefs.interceptEnabled,
    substitutionMode: prefs.substitutionMode,
  });
  return true;
}
