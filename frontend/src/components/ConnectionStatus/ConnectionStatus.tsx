import React from 'react';
import { Wifi, WifiOff, Loader2, AlertCircle } from 'lucide-react';
import type { ConnectionStatus } from '../../types';

interface ConnectionStatusProps {
  status: ConnectionStatus;
}

const STATUS_CONFIG: Record<
  ConnectionStatus,
  { label: string; icon: React.ReactNode; color: string }
> = {
  connected: {
    label: 'Connected',
    icon: <Wifi className="h-3.5 w-3.5" />,
    color: 'text-emerald-400',
  },
  connecting: {
    label: 'Connecting…',
    icon: <Loader2 className="h-3.5 w-3.5 animate-spin" />,
    color: 'text-amber-400',
  },
  disconnected: {
    label: 'Disconnected',
    icon: <WifiOff className="h-3.5 w-3.5" />,
    color: 'text-slate-400',
  },
  error: {
    label: 'Connection Error',
    icon: <AlertCircle className="h-3.5 w-3.5" />,
    color: 'text-red-400',
  },
};

const ConnectionStatusIndicator: React.FC<ConnectionStatusProps> = ({ status }) => {
  const config = STATUS_CONFIG[status];

  return (
    <div
      className={`flex items-center gap-1.5 text-xs font-medium ${config.color}`}
      aria-live="polite"
      role="status"
      title={`WebSocket ${config.label}`}
      aria-label={`WebSocket ${config.label}`}
    >
      {config.icon}
      <span className="hidden xl:inline">{config.label}</span>
    </div>
  );
};

export default ConnectionStatusIndicator;
