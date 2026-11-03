/**
 * micCalibration.ts
 *
 * "Calibrate microphone" (Settings → Audio Capture): the user reads a sentence,
 * we measure the speech level of the captured frames and compare it with what
 * the backend's voice-activity detector needs, then recommend a gain change.
 *
 * The level the VAD needs depends on its engine (/health `pipeline.config.vad_engine`,
 * backend/services/vad.py, decisions.md D21):
 * - `webrtc` detects speech, not loudness. On the validation clips it kept 95%
 *   of speech chunks with the loudest chunk at −44 dBFS, so that is the minimum.
 * - the energy engines (and backends that do not report an engine) need
 *   chunk RMS ≥ 0.015 (≈ −36 dBFS); the adaptive one can go lower, but only
 *   in a quiet room, so the fixed mark is used.
 *
 * The native shell has no input-gain control, so the result is a recommendation
 * with the OS command or setting to change, not an automatic change.
 */

import type { DesktopPlatform } from '../utils/audioDeviceGuidance';
import { SPEECH_RMS, toDbfs } from './inputLevel';

/** How long the user speaks for. */
export const CALIBRATION_MS = 5_000;
/** Minimum speech level for the WebRTC VAD (dBFS of the loudest chunks). */
export const WEBRTC_MIN_SPEECH_DBFS = -44;
/** Level we steer towards: comfortably above any engine's minimum. */
export const TARGET_SPEECH_DBFS = -26;
/** Frames at or above this are close to clipping. */
export const CLIP_DBFS = -3;
/** At or below this the input is effectively silent (muted or wrong device). */
export const NO_SIGNAL_DBFS = -60;
/** Levels within this many dB under the target are left alone. */
const TOLERANCE_DB = 4;

export type CalibrationVerdict = 'no_signal' | 'too_quiet' | 'ok' | 'too_loud';

export interface CalibrationResult {
  verdict: CalibrationVerdict;
  /** Speech level: RMS of the loudest 30% of frames, dBFS. */
  speechDbfs: number;
  /** Loudest frame, dBFS. */
  peakDbfs: number;
  /** Level the active VAD needs, dBFS. */
  minimumDbfs: number;
  /** Gain change towards TARGET_SPEECH_DBFS (0 when the level is fine). */
  recommendedGainDb: number;
  frames: number;
}

/** Minimum speech level (dBFS) for the backend's VAD engine. */
export function minimumSpeechDbfs(vadEngine?: string): number {
  return vadEngine === 'webrtc' ? WEBRTC_MIN_SPEECH_DBFS : toDbfs(SPEECH_RMS);
}

/** Speech threshold as normalised RMS, for the input meter's mark. */
export function speechThresholdRms(vadEngine?: string): number {
  return vadEngine === 'webrtc' ? 10 ** (WEBRTC_MIN_SPEECH_DBFS / 20) : SPEECH_RMS;
}

/** Judge the frame levels (normalised RMS, 0–1) captured while the user spoke. */
export function analyseCalibration(frameRms: readonly number[], vadEngine?: string): CalibrationResult {
  const minimumDbfs = minimumSpeechDbfs(vadEngine);
  const sorted = [...frameRms].sort((a, b) => b - a);
  const loud = sorted.slice(0, Math.max(1, Math.ceil(sorted.length * 0.3)));
  const meanSquare = loud.reduce((s, r) => s + r * r, 0) / loud.length;
  const speechDbfs = sorted.length ? toDbfs(Math.sqrt(meanSquare)) : NO_SIGNAL_DBFS;
  const peakDbfs = sorted.length ? toDbfs(sorted[0]) : NO_SIGNAL_DBFS;

  let verdict: CalibrationVerdict;
  if (speechDbfs <= NO_SIGNAL_DBFS) verdict = 'no_signal';
  else if (peakDbfs >= CLIP_DBFS) verdict = 'too_loud';
  else if (speechDbfs < minimumDbfs || TARGET_SPEECH_DBFS - speechDbfs > TOLERANCE_DB) verdict = 'too_quiet';
  else verdict = 'ok';

  const gain = verdict === 'too_loud' ? Math.min(TARGET_SPEECH_DBFS - speechDbfs, -3) : TARGET_SPEECH_DBFS - speechDbfs;
  const recommendedGainDb =
    verdict === 'ok' || verdict === 'no_signal' ? 0 : Math.round(Math.max(-20, Math.min(30, gain)));
  return { verdict, speechDbfs, peakDbfs, minimumDbfs, recommendedGainDb, frames: frameRms.length };
}

/** Where to change the input gain by `gainDb` on `platform`. */
export function gainHint(gainDb: number, platform: DesktopPlatform): string {
  const raise = gainDb >= 0;
  const amount = `${Math.abs(gainDb)} dB`;
  switch (platform) {
    case 'linux':
      return (
        `Run \`pactl set-source-volume @DEFAULT_SOURCE@ ${raise ? '+' : '-'}${Math.abs(gainDb)}dB\`, ` +
        `or ${raise ? 'raise' : 'lower'} the input volume in Sound settings by about ${amount}.`
      );
    case 'windows':
      return `Settings → System → Sound → Input → your microphone → Input volume: ${raise ? 'raise' : 'lower'} it by about ${amount}.`;
    case 'macos':
      return `System Settings → Sound → Input → Input volume: ${raise ? 'raise' : 'lower'} it by about ${amount}.`;
    default:
      return `${raise ? 'Raise' : 'Lower'} the microphone input volume by about ${amount} in your system's sound settings.`;
  }
}
