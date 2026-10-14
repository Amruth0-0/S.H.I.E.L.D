import { describe, it, expect } from 'vitest';
import { decisionRules } from '../decisionRules';
import { parseEngineConfig } from '../../hooks/useHealthCheck';

describe('decisionRules', () => {
  it('shows the backend defaults when the backend reports nothing', () => {
    const rules = decisionRules(null);
    expect(rules[0]).toMatchObject({ action: 'MUTE', when: 'P(toxic) ≥ 0.70, fusion ≥ 0.70' });
    expect(rules[2]).toMatchObject({ label: 'Offensive', when: 'P(toxic) ≥ 0.50, fusion ≥ 0.55' });
  });

  it('uses the values from /health pipeline.config', () => {
    const config = parseEngineConfig({
      toxicity_model: 'phase2',
      asr_fallback: 'idle',
      toxicity_threshold: 0.6,
      fusion_mask_threshold: 0.5,
      toxic_mask_ignores_emotion: true,
    });
    expect(config?.toxicityModel).toBe('phase2');
    const rules = decisionRules(config);
    expect(rules[0].when).toBe('P(toxic) ≥ 0.60, fusion ≥ 0.70');
    expect(rules[1].when).toBe('P(toxic) ≥ 0.60, any emotion');
    expect(rules[3].when).toBe('fusion below 0.50');
  });

  it('ignores a missing or malformed config', () => {
    expect(parseEngineConfig(undefined)).toBeNull();
    expect(parseEngineConfig('x')).toBeNull();
    expect(parseEngineConfig({ toxicity_threshold: 'high' })?.toxicityThreshold).toBeUndefined();
  });
});
