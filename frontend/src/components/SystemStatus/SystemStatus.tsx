import React from 'react';
import { RefreshCw } from 'lucide-react';
import { useSystemStatus } from '../../hooks/useSystemStatus';
import type { SystemServiceState, SystemServiceStatus } from '../../types';

interface SystemStatusProps {
  className?: string;
}

const STATUS_DOT: Record<SystemServiceStatus, string> = {
  online:   'bg-emerald-400',
  offline:  'bg-red-500',
  degraded: 'bg-amber-400',
  loading:  'bg-white/30 animate-pulse',
};

const STATUS_TEXT: Record<SystemServiceStatus, string> = {
  online:   'text-emerald-400',
  offline:  'text-red-400',
  degraded: 'text-amber-400',
  loading:  'text-white/50',
};

const STATUS_LABEL: Record<SystemServiceStatus, string> = {
  online:   'Online',
  offline:  'Offline',
  degraded: 'Degraded',
  loading:  'Checking…',
};

function ServiceRow({ service }: { service: SystemServiceState }) {
  return (
    <div className="flex items-center justify-between py-2.5">
      <div className="flex items-center gap-3">
        <span
          className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT[service.status]}`}
          aria-hidden="true"
        />
        <span className="text-sm text-white/70">{service.label}</span>
        {service.detail && (
          <span className="text-xs text-white/50">{service.detail}</span>
        )}
      </div>
      <div className="flex items-center gap-2">
        {service.latencyMs !== undefined && service.status === 'online' && (
          <span className="text-xs tabular-nums text-white/50">{service.latencyMs}ms</span>
        )}
        <span className={`text-xs font-medium ${STATUS_TEXT[service.status]}`}>
          {STATUS_LABEL[service.status]}
        </span>
      </div>
    </div>
  );
}

/**
 * SystemStatus
 *
 * Full system health panel listing per-service status:
 * Backend API, WebSocket, SER Model, ASR (Whisper), Toxicity Classifier.
 *
 * Uses the useSystemStatus hook which polls /health every 10s and
 * mirrors the live WebSocket connection state.
 */
const SystemStatus: React.FC<SystemStatusProps> = ({ className = '' }) => {
  const { services, allOnline, anyOffline, refresh } = useSystemStatus();

  const overallLabel = allOnline
    ? 'All Systems Operational'
    : anyOffline
      ? 'Service Disruption'
      : 'Partial Degradation';

  const overallColor = allOnline
    ? 'border-emerald-500/20 bg-emerald-950/20 text-emerald-400'
    : anyOffline
      ? 'border-red-500/20 bg-red-950/20 text-red-400'
      : 'border-amber-500/20 bg-amber-950/20 text-amber-400';

  return (
    <div
      role="region"
      aria-label="System status"
      className={`flex flex-col rounded-xl border border-white/8 bg-white/3 ${className}`}
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/6 px-5 py-3">
        <div>
          <p className="text-xs font-medium tracking-widest text-white/50">SYSTEM STATUS</p>
          <p className={`mt-0.5 text-sm font-semibold ${
            allOnline ? 'text-emerald-400' : anyOffline ? 'text-red-400' : 'text-amber-400'
          }`}>
            {overallLabel}
          </p>
        </div>
        <button
          id="system-status-refresh-button"
          onClick={refresh}
          aria-label="Refresh system status"
          className="flex h-7 w-7 items-center justify-center rounded-md border border-white/10 text-white/50 transition hover:border-white/20 hover:text-white/60"
        >
          <RefreshCw className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Overall badge */}
      <div className="px-5 pt-3">
        <div className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium ${overallColor}`}>
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              allOnline ? 'bg-emerald-400' : anyOffline ? 'bg-red-500' : 'bg-amber-400'
            }`}
            aria-hidden="true"
          />
          {overallLabel}
        </div>
      </div>

      {/* Per-service rows */}
      <div className="flex flex-col divide-y divide-white/4 px-5 pb-2">
        {services.map((service) => (
          <ServiceRow key={service.name} service={service} />
        ))}
      </div>
    </div>
  );
};

export default SystemStatus;
