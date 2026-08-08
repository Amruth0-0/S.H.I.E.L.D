import React from 'react';
import { formatPercent, getToxicityColor } from '../../utils/formatters';

interface ToxicityMeterProps {
  confidence: number;
  label?: string;
}

const ToxicityMeter: React.FC<ToxicityMeterProps> = ({ confidence, label }) => {
  const barColor = getToxicityColor(confidence);
  const pct = Math.round(confidence * 100);

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between">
        <span className="text-xs text-slate-400">{label ?? 'Toxicity'}</span>
        <span className="text-xs font-medium text-slate-300">{formatPercent(confidence)}</span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-700">
        <div
          className={`h-full rounded-full transition-all duration-500 ${barColor}`}
          style={{ width: `${pct}%` }}
          role="progressbar"
          aria-valuenow={pct}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label={`Toxicity ${formatPercent(confidence)}`}
        />
      </div>
    </div>
  );
};

export default ToxicityMeter;
