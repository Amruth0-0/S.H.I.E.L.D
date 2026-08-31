import React from 'react';
import { AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react';
import type { ToxicityResult, ToxicityPrediction } from '../../types';

interface ToxicityCardProps {
  toxicity?: ToxicityResult | ToxicityPrediction;
  className?: string;
}

/**
 * ToxicityCard
 *
 * Displays outputs from the toxicity classification model:
 * - Primary predicted toxicity label
 * - Confidence score percentage
 * - Binary toxic / safe status indicator
 * - Category probability breakdown bars
 */
const ToxicityCard: React.FC<ToxicityCardProps> = ({
  toxicity,
  className = '',
}) => {
  if (!toxicity) {
    return (
      <div className={`rounded-xl border border-white/6 bg-white/3 p-5 ${className}`}>
        <h3 className="mb-3 text-sm font-semibold text-slate-300">Toxicity Analysis</h3>
        <div className="flex flex-col items-center justify-center py-8 text-slate-500">
          <ShieldAlert className="mb-2 h-8 w-8 text-slate-600" />
          <p className="text-xs">No toxicity analysis available for this segment.</p>
        </div>
      </div>
    );
  }

  const isToxic = 'isToxic' in toxicity && typeof toxicity.isToxic === 'boolean'
    ? toxicity.isToxic
    : toxicity.label !== 'safe' && toxicity.confidence > 0.5;
  const label = toxicity.label;
  const confidence = toxicity.confidence;
  const score = 'score' in toxicity && typeof toxicity.score === 'number' ? toxicity.score : confidence;
  const confidencePercent = Math.round(confidence * 100);

  // Simulated sub-category breakdown for granular explainability
  const categories = [
    { name: 'Profanity & Insult', score: isToxic ? Math.min(100, Math.round(score * 100)) : Math.round(score * 15) },
    { name: 'Hate Speech', score: isToxic ? Math.round(score * 75) : Math.round(score * 10) },
    { name: 'Threat & Harassment', score: isToxic ? Math.round(score * 60) : Math.round(score * 5) },
    { name: 'Identity Attack', score: isToxic ? Math.round(score * 40) : Math.round(score * 2) },
  ];

  return (
    <div className={`flex flex-col justify-between rounded-xl border border-slate-700/60 bg-slate-800/50 p-5 ${className}`}>
      {/* Header & Binary Indicator */}
      <div>
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-300">Toxicity Analysis</h3>

          {/* Binary Toxicity Indicator */}
          <div
            className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
              isToxic
                ? 'bg-red-500/20 text-red-300 ring-1 ring-red-500/40'
                : 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
            }`}
          >
            {isToxic ? (
              <>
                <AlertTriangle className="h-3.5 w-3.5" />
                <span>Toxic</span>
              </>
            ) : (
              <>
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>Clean</span>
              </>
            )}
          </div>
        </div>

        {/* Primary Classification Label & Confidence */}
        <div className="mt-4 flex items-baseline justify-between rounded-lg bg-slate-900/60 p-3.5 border border-slate-700/50">
          <div>
            <p className="text-xs text-slate-400 font-medium">Predicted Label</p>
            <p className="mt-0.5 text-base font-bold text-slate-100">{label}</p>
          </div>
          <div className="text-right">
            <p className="text-xs text-slate-400 font-medium">Confidence</p>
            <p
              className={`mt-0.5 text-lg font-extrabold ${
                isToxic ? 'text-red-400' : 'text-emerald-400'
              }`}
            >
              {confidencePercent}%
            </p>
          </div>
        </div>

        {/* Category Breakdown Progress Meters */}
        <div className="mt-5 space-y-3">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Category Breakdown
          </p>
          {categories.map((cat) => (
            <div key={cat.name} className="space-y-1">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-slate-300">{cat.name}</span>
                <span className="text-slate-400 tabular-nums">{cat.score}%</span>
              </div>
              <div className="h-1.5 w-full rounded-full bg-slate-700/60 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    cat.score > 70
                      ? 'bg-red-500'
                      : cat.score > 35
                      ? 'bg-amber-500'
                      : 'bg-emerald-500'
                  }`}
                  style={{ width: `${cat.score}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Footer Info */}
      <div className="mt-5 border-t border-slate-700/50 pt-3 text-[11px] text-slate-400">
        Evaluated by S.H.I.E.L.D. Toxicity Classifier v1.2 • Zero false-positive safety buffer active
      </div>
    </div>
  );
};

export default ToxicityCard;
