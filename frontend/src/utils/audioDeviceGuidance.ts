/**
 * audioDeviceGuidance.ts
 *
 * Turns native-shell audio failures into actionable UI text.
 *
 * The shell (src-tauri/src/audio/guidance.rs) rejects `start_audio_capture`
 * with `"<code>: <message>"` and already writes OS-specific advice into the
 * message. This module parses that string back into a `NativeAudioError` and
 * supplies the virtual-device setup steps for UI that has no shell message
 * (browser mode, Settings hints, unknown rejections).
 */

import type { NativeAudioError, NativeAudioErrorCode } from '../types';

export type DesktopPlatform = 'linux' | 'windows' | 'macos' | 'unknown';

const ERROR_CODES: readonly NativeAudioErrorCode[] = [
  'permission_denied',
  'device_not_found',
  'loopback_unavailable',
  'driver_not_installed',
  'capture_failed',
  'tauri_unavailable',
];

/** Best-effort OS detection from the webview's user agent. */
export function detectPlatform(
  userAgent: string = typeof navigator !== 'undefined' ? navigator.userAgent : '',
): DesktopPlatform {
  const ua = userAgent.toLowerCase();
  if (ua.includes('windows')) return 'windows';
  if (ua.includes('mac os') || ua.includes('macintosh')) return 'macos';
  if (ua.includes('linux') || ua.includes('x11')) return 'linux';
  return 'unknown';
}

/** How to set up the virtual audio device on `platform` (mirrors guidance.rs). */
export function virtualDeviceSetup(platform: DesktopPlatform = detectPlatform()): string {
  switch (platform) {
    case 'linux':
      return (
        'Install pulseaudio-utils (or equivalent) and run `scripts/setup_virtual_sink.sh up`. ' +
        "Route the call app's output to SHIELD_in for System Audio capture, or select " +
        "shield_out as Intercepted Audio Output and SHIELD_mic as the call app's microphone."
      );
    case 'windows':
      return (
        'Install VB-Cable (https://vb-audio.com/Cable/), restart S.H.I.E.L.D., choose ' +
        '"CABLE Input" as Intercepted Audio Output and select "CABLE Output" as the ' +
        'microphone in your call app.'
      );
    case 'macos':
      return (
        'Install BlackHole 2ch (https://existential.audio/blackhole/), restart S.H.I.E.L.D., ' +
        'choose "BlackHole 2ch" as Intercepted Audio Output and select it as the ' +
        'microphone in your call app.'
      );
    default:
      return 'Install a virtual audio cable for your OS and select it as Intercepted Audio Output.';
  }
}

/** Short next step for an error code; empty when the shell message already says it. */
export function nativeErrorGuidance(
  code: NativeAudioErrorCode,
  platform: DesktopPlatform = detectPlatform(),
): string {
  switch (code) {
    case 'permission_denied':
      return platform === 'macos'
        ? 'Open System Settings → Privacy & Security → Microphone and allow S.H.I.E.L.D., then press Start again.'
        : 'Allow microphone access for S.H.I.E.L.D. in your OS privacy settings, then press Start again.';
    case 'loopback_unavailable':
    case 'driver_not_installed':
      return virtualDeviceSetup(platform);
    case 'tauri_unavailable':
      return 'Run the desktop app (`npm run tauri:dev`) for native capture; the browser build streams your microphone only.';
    case 'device_not_found':
    case 'capture_failed':
    default:
      return '';
  }
}

/**
 * Parse a `start_audio_capture` rejection into a NativeAudioError.
 *
 * `"device_not_found: No microphone was found. …"` → `{ code, message }`.
 * Anything else becomes `capture_failed` with the raw text kept, so the user
 * still sees the OS error instead of a generic message.
 */
export function parseNativeError(raw: unknown): NativeAudioError {
  const text =
    typeof raw === 'string'
      ? raw
      : raw instanceof Error
        ? raw.message
        : raw == null
          ? ''
          : String(raw);
  const sep = text.indexOf(': ');
  if (sep > 0) {
    const code = text.slice(0, sep) as NativeAudioErrorCode;
    if (ERROR_CODES.includes(code)) {
      return { code, message: text.slice(sep + 2) };
    }
  }
  return {
    code: 'capture_failed',
    message: text
      ? `Could not start audio capture: ${text}`
      : 'Could not start audio capture. Check that an input device is connected, then press Start again.',
  };
}
