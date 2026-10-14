import { describe, expect, it } from 'vitest';
import { labelToxicityScore, toxicityScore } from '../formatters';

describe('toxicityScore', () => {
  it('uses the backend P(toxic) score, not the label confidence', () => {
    expect(toxicityScore({ confidence: 0.998, score: 0.002 })).toBe(0.002);
  });

  it('falls back to confidence for mock and demo events', () => {
    expect(toxicityScore({ confidence: 0.04 })).toBe(0.04);
  });
});

describe('labelToxicityScore', () => {
  it('inverts a safe label confidence', () => {
    expect(labelToxicityScore('safe', 0.999)).toBeCloseTo(0.001);
  });

  it('keeps toxic and offensive confidences', () => {
    expect(labelToxicityScore('toxic', 0.91)).toBe(0.91);
    expect(labelToxicityScore('offensive', 0.6)).toBe(0.6);
  });

  it('is 0 when nothing was scored', () => {
    expect(labelToxicityScore('unknown', 0)).toBe(0);
  });
});
