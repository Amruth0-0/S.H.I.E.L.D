import React from 'react';
import type { Severity } from '../../types';

type StatusCardVariant = Severity | 'neutral';

interface StatusCardProps {
  label: string;
  value: string | number;
  icon?: React.ReactNode;
  variant?: StatusCardVariant;
  sublabel?: string;
  className?: string;
}

const VARIANT_STYLES: Record<StatusCardVariant, string> = {
  neutral: 'border-white/8 bg-white/3 text-white',
  safe:    'border-emerald-500/20 bg-emerald-950/20 text-emerald-400',
  warn:    'border-amber-500/20 bg-amber-950/20 text-amber-400',
  flag:    'border-orange-500/20 bg-orange-950/20 text-orange-400',
  mute:    'border-red-500/20 bg-red-950/20 text-red-400',
};

const VALUE_COLOR: Record<StatusCardVariant, string> = {
  neutral: 'text-white',
  safe:    'text-emerald-400',
  warn:    'text-amber-400',
  flag:    'text-orange-400',
  mute:    'text-red-400',
};

/**
 * StatusCard
 *
 * Generic metric card with a label, large value, optional icon, and
 * severity-aware color variant. Replaces ad-hoc stat blocks across pages.
 */
const StatusCard: React.FC<StatusCardProps> = ({
  label,
  value,
  icon,
  variant = 'neutral',
  sublabel,
  className = '',
}) => {
  return (
    <div
      className={`flex flex-col gap-1 rounded-lg border p-4 ${VARIANT_STYLES[variant]} ${className}`}
    >
      <div className="flex items-center justify-between">
        <p className="text-xs font-medium uppercase tracking-widest text-white/50">
          {label}
        </p>
        {icon && (
          <span className={`${VALUE_COLOR[variant]} opacity-60`} aria-hidden="true">
            {icon}
          </span>
        )}
      </div>

      <p className={`text-3xl font-black tabular-nums ${VALUE_COLOR[variant]}`}>
        {value}
      </p>

      {sublabel && (
        <p className="text-xs text-white/50">{sublabel}</p>
      )}
    </div>
  );
};

export default StatusCard;
