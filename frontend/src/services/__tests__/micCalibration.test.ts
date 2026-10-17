import { describe, it, expect, beforeEach } from 'vitest';
import {
  analyseCalibration,
  gainHint,
  minimumSpeechDbfs,
  speechThresholdRms,
  TARGET_SPEECH_DBFS,
  WEBRTC_MIN_SPEECH_DBFS,
} from '../micCalibration';
import { _resetLevelForTests, levelHint, publishLevel, SPEECH_RMS, subscribeFrames, toDbfs } from '../inputLevel';

const fromDb = (db: number) => 10 ** (db / 20);
/** 20 frames: 6 of speech at `speechDb`, the rest pauses 30 dB lower. */
const sentence = (speechDb: number) => [
  ...Array(6).fill(fromDb(speechDb)),
  ...Array(14).fill(fromDb(speechDb - 30)),
];

beforeEach(_resetLevelForTests);

describe('VAD speech threshold', () => {
  it('uses the WebRTC minimum when the backend reports webrtc, else the energy mark', () => {
    expect(minimumSpeechDbfs('webrtc')).toBe(WEBRTC_MIN_SPEECH_DBFS);
    expect(speechThresholdRms('webrtc')).toBeCloseTo(fromDb(WEBRTC_MIN_SPEECH_DBFS), 6);
    for (const engine of [undefined, 'energy_fixed', 'energy_adaptive']) {
      expect(speechThresholdRms(engine)).toBe(SPEECH_RMS);
      expect(minimumSpeechDbfs(engine)).toBeCloseTo(toDbfs(SPEECH_RMS), 6);
    }
  });
});

describe('analyseCalibration', () => {
  it('measures speech from the loudest frames, not the pauses', () => {
    const r = analyseCalibration(sentence(-26), 'webrtc');
    expect(r.speechDbfs).toBeCloseTo(-26, 0);
    expect(r.verdict).toBe('ok');
    expect(r.recommendedGainDb).toBe(0);
  });

  it('flags the demo headset at 100% gain and recommends the missing gain', () => {
    // AB13X: speech peaks around 0.008 RMS (-42 dBFS).
    const r = analyseCalibration(sentence(-42), 'webrtc');
    expect(r.verdict).toBe('too_quiet');
    expect(r.recommendedGainDb).toBe(TARGET_SPEECH_DBFS + 42);
  });

  it('is stricter for the energy VAD than for WebRTC', () => {
    expect(analyseCalibration(sentence(-40), 'energy_fixed').speechDbfs).toBeLessThan(minimumSpeechDbfs('energy_fixed'));
    expect(analyseCalibration(sentence(-40), 'webrtc').speechDbfs).toBeGreaterThan(minimumSpeechDbfs('webrtc'));
  });

  it('warns about clipping and recommends lowering the gain', () => {
    const r = analyseCalibration([fromDb(-1), ...sentence(-20)], 'webrtc');
    expect(r.verdict).toBe('too_loud');
    expect(r.recommendedGainDb).toBeLessThan(0);
  });

  it('reports no signal for silence or no frames', () => {
    expect(analyseCalibration(Array(20).fill(0)).verdict).toBe('no_signal');
    expect(analyseCalibration([]).verdict).toBe('no_signal');
    expect(analyseCalibration([]).recommendedGainDb).toBe(0);
  });

  it('caps the recommendation', () => {
    expect(analyseCalibration(sentence(-59), 'webrtc').recommendedGainDb).toBe(30);
  });
});

describe('gainHint', () => {
  it('gives a pactl command on Linux and settings paths elsewhere', () => {
    expect(gainHint(16, 'linux')).toContain('pactl set-source-volume @DEFAULT_SOURCE@ +16dB');
    expect(gainHint(-6, 'linux')).toContain('@DEFAULT_SOURCE@ -6dB');
    expect(gainHint(10, 'windows')).toMatch(/Input volume: raise it by about 10 dB/);
    expect(gainHint(10, 'macos')).toMatch(/System Settings → Sound → Input/);
    expect(gainHint(-4, 'unknown')).toMatch(/^Lower/);
  });
});

describe('inputLevel hooks used by calibration', () => {
  it('passes every frame level to frame subscribers', () => {
    const seen: number[] = [];
    const off = subscribeFrames((rms) => seen.push(rms));
    publishLevel(0.01);
    publishLevel(0.02);
    off();
    publishLevel(0.03);
    expect(seen).toEqual([0.01, 0.02]);
  });

  it('judges "too quiet" against the engine threshold it is given', () => {
    publishLevel(0.008, 0);
    publishLevel(0.008, 6_000);
    const s = { rms: 0.008, recentPeak: 0.008, startedAt: 0, lastSpeechAt: 6_000, lastSilenceAt: null };
    expect(levelHint(s, 6_000)).toBe('quiet');
    expect(levelHint(s, 6_000, speechThresholdRms('webrtc'))).toBeNull();
  });
});
