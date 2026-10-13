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
    <article className="group rounded-xl border border-slate-700/60 bg-slate-800/50 p-4 backdrop-blur-sm transition-all duration-200 hover:border-slate-600 hover:bg-slate-800/80">
      {/* Header */}
      <div className="mb-3 flex items-center justify-between gap-2">
        <time className="text-xs tabular-nums text-slate-400">
          {formatTimestamp(event.timestamp)}
        </time>
        <div className="flex items-center gap-2">
          <StatusBadge severity={event.severity} size="sm" />
          <span className="rounded-md bg-slate-700/50 px-2 py-0.5 text-xs text-slate-400">
            {event.action}
          </span>
        </div>
      </div>

      {/* Transcript */}
      {event.transcript && (
        <p className="mb-3 rounded-lg bg-slate-900/50 px-3 py-2 text-sm italic text-slate-300">
          "{truncate(event.transcript)}"
        </p>
      )}

      {/* Predictions */}
      <div className="grid grid-cols-2 gap-4">
        <div>
          <p className="mb-1.5 text-xs font-medium uppercase tracking-wider text-slate-500">
            Emotion
          </p>
          <EmotionBadge
            emotion={event.emotion.emotion}
            confidence={event.emotion.confidence}
          />
        </div>
        <div>
          <p className="mb-1.5 text-xs font-medium uppercase tracking-wider text-slate-500">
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
