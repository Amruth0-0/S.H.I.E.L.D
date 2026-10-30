/**
 * inputLevel.ts
 *
 * The real microphone level, from the PCM frames sent to the backend, and
 * whether the backend has heard speech lately. Lets the Console warn when the
 * input is too quiet for the backend's voice-activity detector: a quiet mic
 * otherwise fails silently (no decisions, no error).
 *
 * Kept outside React state: frames arrive 4× a second and only the meter
 * subscribes (useSyncExternalStore), so pages do not re-render per frame.
 */

import { wsService } from './websocket.service';

/**
 * Normalised RMS the backend's energy VAD treats as speech
 * (backend/services/vad.py `_energy_vad_check`: rms / 32768 ≥ 0.015, about −36 dBFS).
 * The WebRTC engine needs less (`micCalibration.speechThresholdRms`).
 */
export const SPEECH_RMS = 0.015;

/** How long a too-quiet input must last before we say so. */
export const QUIET_AFTER_MS = 5_000;
/** How long without a backend speech chunk before we say so. */
export const NO_SPEECH_AFTER_MS = 10_000;

export interface InputLevelState {
  /** Latest frame's normalised RMS (0–1). */
  rms: number;
  /** Loudest frame over the last QUIET_AFTER_MS. */
  recentPeak: number;
  /** When the current capture started sending frames (ms epoch), null when idle. */
  startedAt: number | null;
  /** Last backend `chunk_processed` (speech) / `chunk_filtered` (silence), ms epoch. */
  lastSpeechAt: number | null;
  lastSilenceAt: number | null;
}

const IDLE: InputLevelState = { rms: 0, recentPeak: 0, startedAt: null, lastSpeechAt: null, lastSilenceAt: null };

let state: InputLevelState = IDLE;
let history: { t: number; rms: number }[] = [];
const listeners = new Set<() => void>();
const frameListeners = new Set<(rms: number) => void>();
let wsHooked = false;

function emit(next: InputLevelState) {
  state = next;
  listeners.forEach((l) => l());
}

/** Normalised RMS of little-endian signed 16-bit PCM bytes. */
export function pcm16Rms(bytes: Uint8Array): number {
  const n = Math.floor(bytes.length / 2);
  if (n === 0) return 0;
  const view = new DataView(bytes.buffer, bytes.byteOffset, n * 2);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = view.getInt16(i * 2, true);
    sum += v * v;
  }
  return Math.min(Math.sqrt(sum / n) / 32768, 1);
}

/** Record one captured frame's level. */
export function publishLevel(rms: number, now = Date.now()): void {
  history.push({ t: now, rms });
  history = history.filter((h) => now - h.t <= QUIET_AFTER_MS);
  const recentPeak = history.reduce((m, h) => Math.max(m, h.rms), 0);
  emit({ ...state, rms, recentPeak, startedAt: state.startedAt ?? now });
  frameListeners.forEach((l) => l(rms));
}

/** Called with every captured frame's level (microphone calibration). */
export function subscribeFrames(listener: (rms: number) => void): () => void {
  frameListeners.add(listener);
  return () => frameListeners.delete(listener);
}

/** Capture stopped: the meter goes flat and the hints reset. */
export function resetLevel(): void {
  history = [];
  emit(IDLE);
}

/** Backend verdict on a 500 ms chunk (`chunk_processed` = speech, `chunk_filtered` = silence). */
export function markBackendChunk(isSpeech: boolean, now = Date.now()): void {
  emit(isSpeech ? { ...state, lastSpeechAt: now } : { ...state, lastSilenceAt: now });
}

function hookWs() {
  if (wsHooked) return;
  wsHooked = true;
  wsService.on('chunk_processed', () => markBackendChunk(true));
  wsService.on('chunk_filtered', () => markBackendChunk(false));
}

export function subscribeLevel(listener: () => void): () => void {
  hookWs();
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getLevel(): InputLevelState {
  return state;
}

export type LevelHint = 'quiet' | 'no_speech' | null;

/**
 * What, if anything, to tell the user about the input:
 * - `quiet`: for QUIET_AFTER_MS no frame reached the speech threshold
 *   (`speechRms`, the active VAD engine's);
 * - `no_speech`: the backend keeps getting audio but has called none of it
 *   speech for NO_SPEECH_AFTER_MS.
 */
export function levelHint(s: InputLevelState, now = Date.now(), speechRms = SPEECH_RMS): LevelHint {
  if (s.startedAt === null) return null;
  const running = now - s.startedAt;
  if (running >= QUIET_AFTER_MS && s.recentPeak < speechRms) return 'quiet';
  const heardSilence = s.lastSilenceAt !== null && now - s.lastSilenceAt < 2_000;
  const sinceSpeech = now - (s.lastSpeechAt ?? s.startedAt);
  if (running >= NO_SPEECH_AFTER_MS && heardSilence && sinceSpeech >= NO_SPEECH_AFTER_MS) return 'no_speech';
  return null;
}

/** dBFS for display (−∞ clamped to −60). */
export function toDbfs(rms: number): number {
  return rms <= 0 ? -60 : Math.max(-60, 20 * Math.log10(rms));
}

/** @internal — tests only. */
export function _resetLevelForTests() {
  history = [];
  state = IDLE;
  listeners.clear();
  frameListeners.clear();
}
