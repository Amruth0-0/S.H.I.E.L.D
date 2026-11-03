import { describe, it, expect } from 'vitest';
import {
  PcmFramer,
  encodeFrame,
  FRAME_SAMPLES,
  SEQ_HEADER_BYTES,
  TARGET_SAMPLE_RATE,
} from '../pcmFramer';

function collect(inputRate: number) {
  const frames: { seq: number; header: number; pcm: Int16Array; bytes: number }[] = [];
  const framer = new PcmFramer(inputRate, (buf, seq) => {
    const view = new DataView(buf);
    const pcm = new Int16Array(FRAME_SAMPLES);
    for (let i = 0; i < FRAME_SAMPLES; i++) pcm[i] = view.getInt16(SEQ_HEADER_BYTES + i * 2, true);
    frames.push({ seq, header: view.getUint32(0, true), pcm, bytes: buf.byteLength });
  });
  return { framer, frames };
}

function sine(rate: number, seconds: number, hz = 440, amp = 0.5): Float32Array {
  const out = new Float32Array(Math.round(rate * seconds));
  for (let i = 0; i < out.length; i++) out[i] = amp * Math.sin((2 * Math.PI * hz * i) / rate);
  return out;
}

/** Push `signal` in blocks of `block` samples (like ScriptProcessorNode). */
function pushBlocks(framer: PcmFramer, signal: Float32Array, block: number) {
  for (let i = 0; i < signal.length; i += block) framer.push(signal.subarray(i, i + block));
}

describe('encodeFrame', () => {
  it('writes [uint32 LE seq][i16 LE PCM]', () => {
    const buf = encodeFrame(0x01020304, Int16Array.from([1, -1, 32767, -32768]));
    expect(Array.from(new Uint8Array(buf))).toEqual([
      0x04, 0x03, 0x02, 0x01, // seq LE
      0x01, 0x00, 0xff, 0xff, 0xff, 0x7f, 0x00, 0x80,
    ]);
  });
});

describe('PcmFramer', () => {
  it.each([48_000, 44_100, 16_000])(
    'emits 250 ms 16 kHz frames with 0-based monotonic seq from %i Hz input',
    (rate) => {
      const { framer, frames } = collect(rate);
      pushBlocks(framer, sine(rate, 2), 4096);

      // 2 s of audio → 8 full frames (the 9th may be partially buffered)
      expect(frames.length).toBe(8);
      frames.forEach((f, i) => {
        expect(f.seq).toBe(i);
        expect(f.header).toBe(i);
        expect(f.bytes).toBe(SEQ_HEADER_BYTES + FRAME_SAMPLES * 2);
      });
      expect(framer.seq).toBe(8);
    },
  );

  it('resamples to 16 kHz without discontinuities at block boundaries', () => {
    const rate = 48_000;
    const { framer, frames } = collect(rate);
    // Odd block size so boundaries land on fractional read positions.
    pushBlocks(framer, sine(rate, 1), 1001);

    const out = new Int16Array(frames.length * FRAME_SAMPLES);
    frames.forEach((f, i) => out.set(f.pcm, i * FRAME_SAMPLES));

    // Compare against an ideal 440 Hz sine sampled at 16 kHz.
    let maxErr = 0;
    for (let i = 0; i < out.length; i++) {
      const ideal = 0.5 * Math.sin((2 * Math.PI * 440 * i) / TARGET_SAMPLE_RATE) * 0x7fff;
      maxErr = Math.max(maxErr, Math.abs(out[i] - ideal));
    }
    expect(maxErr).toBeLessThan(0.01 * 0x7fff);
  });

  it('clamps out-of-range input to the i16 range', () => {
    const { framer, frames } = collect(TARGET_SAMPLE_RATE);
    framer.push(new Float32Array(FRAME_SAMPLES).fill(2));
    framer.push(new Float32Array(FRAME_SAMPLES).fill(-2));
    expect(frames[0].pcm.every((s) => s === 32767)).toBe(true);
    expect(frames[1].pcm.every((s) => s === -32768)).toBe(true);
  });

  it('rejects a non-positive input rate', () => {
    expect(() => new PcmFramer(0, () => undefined)).toThrow();
  });
});
