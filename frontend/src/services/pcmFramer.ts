/**
 * PcmFramer — turns browser microphone audio into backend wire frames.
 *
 * The browser dev-mode fallback has no native shell, so it has to produce
 * exactly what the shell sends to `/ws/audio/{session_id}`:
 *
 *   [uint32 LE seq][250 ms of 16 kHz mono signed 16-bit LE PCM]
 *
 * `seq` is 0-based, increments by one per frame and is never rewound for
 * the lifetime of the framer — the backend counts seq gaps as dropped
 * frames, so a frame that is produced but not sent must still consume a seq.
 *
 * Input is Float32 audio at whatever rate the AudioContext runs at
 * (usually 44.1 or 48 kHz); it is linearly resampled to 16 kHz, with the
 * fractional read position carried across `push()` calls so block
 * boundaries do not introduce clicks or drift.
 */

export const TARGET_SAMPLE_RATE = 16_000;
export const FRAME_SAMPLES = TARGET_SAMPLE_RATE / 4; // 250 ms
export const SEQ_HEADER_BYTES = 4;

export type FrameHandler = (frame: ArrayBuffer, seq: number) => void;

/** Encode one wire frame: uint32 LE `seq` followed by the PCM samples. */
export function encodeFrame(seq: number, pcm: Int16Array): ArrayBuffer {
  const buf = new ArrayBuffer(SEQ_HEADER_BYTES + pcm.length * 2);
  const view = new DataView(buf);
  view.setUint32(0, seq >>> 0, true);
  for (let i = 0; i < pcm.length; i++) {
    view.setInt16(SEQ_HEADER_BYTES + i * 2, pcm[i], true);
  }
  return buf;
}

function toInt16(sample: number): number {
  const s = Math.max(-1, Math.min(1, sample));
  return s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
}

export class PcmFramer {
  private readonly step: number; // input samples per output sample
  private readonly frame = new Int16Array(FRAME_SAMPLES);
  private filled = 0;
  private nextSeq = 0;
  /** Read position into the *current* input block (may be negative: -1 = `prev`). */
  private pos = 0;
  /** Last sample of the previous block, for interpolating across the boundary. */
  private prev = 0;
  private readonly onFrame: FrameHandler;

  constructor(inputSampleRate: number, onFrame: FrameHandler) {
    if (!(inputSampleRate > 0)) {
      throw new Error(`Invalid input sample rate: ${inputSampleRate}`);
    }
    this.step = inputSampleRate / TARGET_SAMPLE_RATE;
    this.onFrame = onFrame;
  }

  /** Feed one block of mono Float32 samples in [-1, 1]. */
  push(input: Float32Array): void {
    const n = input.length;
    if (n === 0) return;

    while (this.pos <= n - 1) {
      const i = Math.floor(this.pos);
      const frac = this.pos - i;
      const a = i < 0 ? this.prev : input[i];
      const b = input[i + 1 < n ? i + 1 : n - 1];
      this.frame[this.filled++] = toInt16(a + (b - a) * frac);
      if (this.filled === FRAME_SAMPLES) this.emit();
      this.pos += this.step;
    }

    this.prev = input[n - 1];
    this.pos -= n;
  }

  /** seq the next emitted frame will carry. */
  get seq(): number {
    return this.nextSeq;
  }

  private emit(): void {
    const seq = this.nextSeq++;
    this.filled = 0;
    this.onFrame(encodeFrame(seq, this.frame), seq);
  }
}
