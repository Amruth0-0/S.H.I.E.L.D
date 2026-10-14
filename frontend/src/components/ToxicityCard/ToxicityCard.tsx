import React from 'react';
import { Zap } from 'lucide-react';
import type { ToxicityPrediction } from '../../types';
import { getToxicityColor, formatPercent, toxicityScore } from '../../utils/formatters';

interface ToxicityCardProps {
  toxicity?: ToxicityPrediction;
  className?: string;
}

/**
 * ToxicityCard
 *
 * Full-panel toxicity display card showing:
 * - Confidence percentage (large, colour-coded)
 * - Progress bar fill
 * - Toxicity label and isToxic indicator
 *
 * Renders an empty placeholder when no toxicity data is available.
 */
const ToxicityCard: React.FC<ToxicityCardProps> = ({ toxicity, className = '' }) => {
  if (!toxicity) {
    return (
      <div
        className={`flex flex-col items-center justify-center gap-2 rounded-xl border border-white/8 bg-white/2 py-10 ${className}`}
      >
        <Zap className="h-6 w-6 text-white/15" />
        <p className="text-sm text-white/25">No toxicity data yet</p>
      </div>
    );
  }

  const score = toxicityScore(toxicity);
  const pct = Math.round(score * 100);
  const barColorClass = getToxicityColor(score);

  const scoreColor =
    pct > 60 ? 'text-red-400' : pct > 30 ? 'text-amber-400' : 'text-emerald-400';

  const statusLabel =
    toxicity.isToxic === true || pct > 50
      ? 'Toxic'
      : toxicity.isToxic === false || pct <= 20
        ? 'Clean'
        : 'Borderline';

  const statusColor =
    statusLabel === 'Toxic'
      ? 'border-red-500/25 bg-red-950/25 text-red-400'
      : statusLabel === 'Clean'
        ? 'border-emerald-500/25 bg-emerald-950/25 text-emerald-400'
        : 'border-amber-500/25 bg-amber-950/25 text-amber-400';

  return (
    <div
      role="region"
      aria-label="Toxicity analysis"
      className={`flex flex-col gap-4 rounded-xl border border-slate-700/60 bg-slate-800/50 p-5 ${className}`}
    >
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-widest text-white/30">
            Toxicity Score
          </p>
          <p className={`mt-1 text-4xl font-black tabular-nums ${scoreColor}`}>
            {pct}
            <span className="text-xl font-semibold">%</span>
          </p>
        </div>
        <div className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${statusColor}`}>
          <span className={`h-1.5 w-1.5 rounded-full ${barColorClass}`} aria-hidden="true" />
          {statusLabel}
        </div>
      </div>

      {/* Progress bar */}
      <div className="h-2.5 w-full overflow-hidden rounded-full bg-white/8">
        <div
          role="progressbar"
          aria-valuenow={pct}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label={`Toxicity ${formatPercent(score)}`}
          className={`h-full rounded-full transition-all duration-500 ${barColorClass}`}
          style={{ width: `${pct}%` }}
        />
      </div>

      {/* Label row */}
      <div className="flex items-center justify-between text-xs text-white/30">
        <span className="capitalize">{toxicity.label.replace(/_/g, ' ')}</span>
        {toxicity.score !== undefined && (
          <span className="tabular-nums">
            score: <span className="text-white/50">{toxicity.score.toFixed(3)}</span>
          </span>
        )}
      </div>
    </div>
  );
};

export default ToxicityCard;
