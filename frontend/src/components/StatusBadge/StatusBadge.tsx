import React from 'react';
import type { Severity } from '../../types';
import { SEVERITY_BG, SEVERITY_COLORS, SEVERITY_LABELS } from '../../utils/formatters';

interface StatusBadgeProps {
  severity: Severity;
  size?: 'sm' | 'md';
}

const StatusBadge: React.FC<StatusBadgeProps> = ({ severity, size = 'md' }) => {
  const sizeClasses = size === 'sm' ? 'px-2 py-0.5 text-xs' : 'px-2.5 py-1 text-sm';

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-medium ${sizeClasses} ${SEVERITY_BG[severity]} ${SEVERITY_COLORS[severity]}`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          severity === 'safe'
            ? 'bg-emerald-400'
            : severity === 'warn'
              ? 'bg-amber-400'
              : severity === 'flag'
                ? 'bg-orange-400'
                : 'bg-red-500'
        }`}
      />
      {SEVERITY_LABELS[severity]}
    </span>
  );
};

export default StatusBadge;
