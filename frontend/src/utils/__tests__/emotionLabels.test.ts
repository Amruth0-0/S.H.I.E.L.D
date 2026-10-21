import { describe, it, expect } from 'vitest';
import { EMOTION_EMOJI, EMOTION_LABELS, emotionsInData } from '../formatters';
import type { EmotionChartPoint } from '../../types';

const empty = {
  angry: null, fear: null, sad: null, happy: null, neutral: null,
  disgust: null, surprise: null, aggressive: null, non_aggressive: null,
};

describe('emotionsInData', () => {
  it('lists only the binary labels when the binary SER gate is active', () => {
    const data: EmotionChartPoint[] = [
      { ...empty, time: '10:00:01', aggressive: 0.91 },
      { ...empty, time: '10:00:03', non_aggressive: 0.72 },
    ];
    expect(emotionsInData(data)).toEqual(['aggressive', 'non_aggressive']);
  });

  it('lists the 7-class labels that occur when a 7-class head is active', () => {
    const data: EmotionChartPoint[] = [
      { ...empty, time: '10:00:01', angry: 0.8 },
      { ...empty, time: '10:00:02', neutral: 0.6 },
    ];
    expect(emotionsInData(data)).toEqual(['angry', 'neutral']);
  });
});

describe('binary SER labels', () => {
  it('have a readable label and an emoji', () => {
    expect(EMOTION_LABELS.aggressive).toBe('Aggressive');
    expect(EMOTION_LABELS.non_aggressive).toBe('Not aggressive');
    expect(EMOTION_EMOJI.aggressive).toBeTruthy();
    expect(EMOTION_EMOJI.non_aggressive).toBeTruthy();
  });
});
