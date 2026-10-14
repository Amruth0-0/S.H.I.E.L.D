import { describe, it, expect, beforeEach } from 'vitest';
import {
  _resetLevelForTests,
  getLevel,
  levelHint,
  markBackendChunk,
  pcm16Rms,
  publishLevel,
  resetLevel,
  SPEECH_RMS,
  toDbfs,
} from '../inputLevel';

beforeEach(_resetLevelForTests);

function pcm(samples: number[]): Uint8Array {
  const a = new Int16Array(samples);
  return new Uint8Array(a.buffer);
}

describe('pcm16Rms', () => {
  it('matches the backend energy VAD scale (rms / 32768)', () => {
    expect(pcm16Rms(pcm([0, 0, 0, 0]))).toBe(0);
    expect(pcm16Rms(pcm([16384, -16384]))).toBeCloseTo(0.5);
    expect(pcm16Rms(pcm([491, -491]))).toBeCloseTo(SPEECH_RMS, 3);
  });

  it('reads from a view with an offset (frame after the seq header)', () => {
    const frame = new Uint8Array(4 + 4);
    new DataView(frame.buffer).setInt16(4, 16384, true);
    new DataView(frame.buffer).setInt16(6, -16384, true);
    expect(pcm16Rms(new Uint8Array(frame.buffer, 4))).toBeCloseTo(0.5);
  });
});

describe('levelHint', () => {
  it('says nothing while idle or just started', () => {
    expect(levelHint(getLevel(), 0)).toBeNull();
    publishLevel(0.001, 0);
    expect(levelHint(getLevel(), 1000)).toBeNull();
  });

  it('flags an input that stays below the speech level for 5 s', () => {
    for (let t = 0; t <= 6000; t += 250) publishLevel(0.008, t); // AB13X at 100 %
    expect(levelHint(getLevel(), 6000)).toBe('quiet');
  });

  it('a loud frame in the last 5 s clears the quiet hint', () => {
    for (let t = 0; t <= 6000; t += 250) publishLevel(t === 4000 ? 0.05 : 0.008, t);
    expect(levelHint(getLevel(), 6000)).toBeNull();
  });

  it('flags loud audio the backend never calls speech, after 10 s', () => {
    for (let t = 0; t <= 11000; t += 250) publishLevel(0.05, t);
    markBackendChunk(false, 10900);
    expect(levelHint(getLevel(), 11000)).toBe('no_speech');
    markBackendChunk(true, 11000);
    expect(levelHint(getLevel(), 11000)).toBeNull();
  });

  it('reset clears everything', () => {
    publishLevel(0.2, 0);
    resetLevel();
    expect(getLevel().startedAt).toBeNull();
    expect(getLevel().rms).toBe(0);
  });
});

it('toDbfs clamps silence to −60', () => {
  expect(toDbfs(0)).toBe(-60);
  expect(toDbfs(1)).toBe(0);
  expect(Math.round(toDbfs(SPEECH_RMS))).toBe(-36);
});
