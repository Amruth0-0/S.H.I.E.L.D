import { describe, it, expect } from 'vitest';
import { modelServiceStates } from '../useSystemStatus';

// GET /health from a backend with PIPELINE_MODE=mock / real.
const model = (o: Record<string, unknown>) => ({
  loaded: true,
  implementation: 'X',
  mock: false,
  detail: null,
  error: null,
  ...o,
});

describe('modelServiceStates', () => {
  it('reads pipeline.models from /health (real models loaded)', () => {
    const states = modelServiceStates({
      status: 'ok',
      pipeline: {
        mode: 'real',
        ready: true,
        models: {
          ser: model({ implementation: 'SERInference' }),
          asr: model({ implementation: 'WhisperASR', detail: 'small.en' }),
          toxicity: model({ implementation: 'DistilBertToxicity' }),
        },
      },
    });
    expect(states.ser_model).toEqual({ status: 'online', detail: 'SERInference' });
    expect(states.asr_model).toEqual({ status: 'online', detail: 'small.en' });
    expect(states.toxicity_model.status).toBe('online');
  });

  it('marks mock models degraded and missing models offline with the load error', () => {
    const states = modelServiceStates({
      pipeline: {
        mode: 'real',
        ready: false,
        models: {
          ser: model({
            loaded: false,
            implementation: 'unavailable',
            error: 'ser_w2v.onnx not found',
          }),
          asr: model({ mock: true, implementation: 'MockASRService' }),
        },
      },
    });
    expect(states.ser_model).toEqual({
      status: 'offline',
      detail: 'Not loaded: ser_w2v.onnx not found',
    });
    expect(states.asr_model.status).toBe('degraded');
    expect(states.asr_model.detail).toMatch(/Mock/);
    expect(states.toxicity_model).toEqual({
      status: 'degraded',
      detail: 'Not reported by /health',
    });
  });
});
