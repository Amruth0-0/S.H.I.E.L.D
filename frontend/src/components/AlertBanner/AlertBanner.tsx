import React, { useEffect, useState } from 'react';
import { AlertTriangle, X } from 'lucide-react';
import type { ModerationEvent } from '../../types';
import { SEVERITY_LABELS, truncate } from '../../utils/formatters';

interface AlertBannerProps {
  event: ModerationEvent;
  autoDismissMs?: number;
  onDismiss?: () => void;
}

const AlertBanner: React.FC<AlertBannerProps> = ({
  event,
  autoDismissMs = 8000,
  onDismiss,
}) => {
  const [visible, setVisible] = useState(true);

  useEffect(() => {
    const timer = setTimeout(() => {
      setVisible(false);
      onDismiss?.();
    }, autoDismissMs);
    return () => clearTimeout(timer);
  }, [autoDismissMs, onDismiss]);

  const handleDismiss = () => {
    setVisible(false);
    onDismiss?.();
  };

  if (!visible) return null;

  const isHighSeverity = event.severity === 'mute' || event.severity === 'flag';
  const colorClass = isHighSeverity
    ? 'bg-red-950/80 border-red-500/50 text-red-200'
    : 'bg-amber-950/80 border-amber-500/50 text-amber-200';

  return (
    <div
      role="alert"
      className={`flex items-start gap-3 rounded-xl border px-4 py-3 text-sm backdrop-blur-sm ${colorClass} animate-in slide-in-from-top-2 duration-300`}
    >
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="flex-1">
        <span className="font-semibold">{SEVERITY_LABELS[event.severity]}:</span>{' '}
        {event.transcript ? `"${truncate(event.transcript, 60)}"` : `Action: ${event.action}`}
      </div>
      <button
        onClick={handleDismiss}
        aria-label="Dismiss alert"
        className="ml-auto shrink-0 opacity-70 transition-opacity hover:opacity-100"
      >
        <X className="h-4 w-4" />
      </button>
    </div>
  );
};

export default AlertBanner;
