import React from 'react';
import type { LucideIcon } from 'lucide-react';
import { TrendingUp, TrendingDown, Minus } from 'lucide-react';

interface StatCardProps {
  label: string;
  value: number | string;
  icon: LucideIcon;
  iconColor?: string;
  trend?: 'up' | 'down' | 'flat';
  trendValue?: string;
  description?: string;
}

const TREND_ICONS = {
  up: TrendingUp,
  down: TrendingDown,
  flat: Minus,
};

const TREND_COLORS = {
  up: 'text-emerald-400',
  down: 'text-red-400',
  flat: 'text-slate-400',
};

const StatCard: React.FC<StatCardProps> = ({
  label,
  value,
  icon: Icon,
  iconColor = 'text-indigo-400',
  trend,
  trendValue,
  description,
}) => {
  const TrendIcon = trend ? TREND_ICONS[trend] : null;

  return (
    <div className="rounded-xl border border-slate-700/60 bg-slate-800/50 p-5 backdrop-blur-sm">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-sm text-slate-400">{label}</p>
          <p className="mt-1 text-3xl font-bold tabular-nums text-slate-100">{value}</p>
          {description && (
            <p className="mt-1 text-xs text-slate-500">{description}</p>
          )}
        </div>
        <div className={`rounded-lg bg-slate-700/50 p-2.5 ${iconColor}`}>
          <Icon className="h-5 w-5" />
        </div>
      </div>

      {trend && TrendIcon && (
        <div className={`mt-3 flex items-center gap-1 text-xs ${TREND_COLORS[trend]}`}>
          <TrendIcon className="h-3.5 w-3.5" />
          {trendValue && <span>{trendValue}</span>}
        </div>
      )}
    </div>
  );
};

export default StatCard;
