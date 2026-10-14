import React from 'react';
import type { ModerationEvent } from '../../types';
import { formatTimestamp, truncate, toxicityScore } from '../../utils/formatters';
import StatusBadge from '../StatusBadge';
import EmotionBadge from '../EmotionBadge';
import ToxicityMeter from '../ToxicityMeter';

interface ModerationCardProps {
  event: ModerationEvent;
}

const ModerationCard: React.FC<ModerationCardProps> = ({ event }) => {
  return (
    <article className="group rounded-xl border border-white/8 bg-white/3 p-4 backdrop-blur-sm transition-all duration-200 hover:border-white/15 hover:bg-white/5">
      {/* Header */}
      <div className="mb-3 flex items-center justify-between gap-2">
        <time className="text-xs tabular-nums text-white/60">
          {formatTimestamp(event.timestamp)}
        </time>
        <div className="flex items-center gap-2">
          <StatusBadge severity={event.severity} size="sm" />
          <span className="rounded-md bg-white/6 px-2 py-0.5 text-xs text-white/60">
            {event.action}
          </span>
        </div>
      </div>

      {/* Transcript */}
      {event.transcript && (
        <p className="mb-3 rounded-lg bg-white/2 px-3 py-2 text-sm italic text-white/70">
          "{truncate(event.transcript)}"
        </p>
      )}

      {/* Predictions */}
      <div className="grid grid-cols-2 gap-4">
        <div>
          <p className="mb-1.5 text-xs font-medium uppercase tracking-wider text-white/60">
            Emotion
          </p>
          <EmotionBadge
            emotion={event.emotion.emotion}
            confidence={event.emotion.confidence}
          />
        </div>
        <div>
          <p className="mb-1.5 text-xs font-medium uppercase tracking-wider text-white/60">
            Toxicity
          </p>
          <ToxicityMeter
            confidence={toxicityScore(event.toxicity)}
            label={event.toxicity.label}
          />
        </div>
      </div>
    </article>
  );
};

export default ModerationCard;
