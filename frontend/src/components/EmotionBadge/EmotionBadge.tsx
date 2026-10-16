import React from 'react';
import type { Emotion } from '../../types';
import {
  EMOTION_COLORS,
  EMOTION_EMOJI,
  EMOTION_LABELS,
  formatPercent,
} from '../../utils/formatters';

interface EmotionBadgeProps {
  emotion: Emotion;
  confidence: number;
  showConfidence?: boolean;
}

const EmotionBadge: React.FC<EmotionBadgeProps> = ({
  emotion,
  confidence,
  showConfidence = true,
}) => {
  const color = EMOTION_COLORS[emotion];

  return (
    <div className="flex items-center gap-2">
      <span className="text-base leading-none">{EMOTION_EMOJI[emotion]}</span>
      <div className="flex flex-col">
        <span className="text-sm font-medium text-white/80">{EMOTION_LABELS[emotion]}</span>
        {showConfidence && (
          <div className="mt-1 flex items-center gap-1.5">
            <div className="h-1 w-16 overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{
                  width: `${confidence * 100}%`,
                  backgroundColor: color,
                }}
              />
            </div>
            <span className="text-xs text-white/60">{formatPercent(confidence)}</span>
          </div>
        )}
      </div>
    </div>
  );
};

export default EmotionBadge;
