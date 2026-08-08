import React from 'react';
import { useNavigate } from 'react-router-dom';
import { Clock, Activity, AlertTriangle } from 'lucide-react';
import type { Session } from '../../types';
import { formatDate, formatDuration } from '../../utils/formatters';
import StatusBadge from '../StatusBadge';

interface SessionCardProps {
  session: Session;
}

const STATUS_TO_SEVERITY = {
  active: 'safe',
  inactive: 'safe',
  flagged: 'flag',
} as const;

const SessionCard: React.FC<SessionCardProps> = ({ session }) => {
  const navigate = useNavigate();

  return (
    <button
      onClick={() => navigate(`/sessions/${session.id}`)}
      className="group w-full rounded-xl border border-slate-700/60 bg-slate-800/50 p-4 text-left backdrop-blur-sm transition-all duration-200 hover:border-slate-600 hover:bg-slate-800/80 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
      aria-label={`Open session ${session.id}`}
    >
      {/* Header */}
      <div className="mb-3 flex items-start justify-between gap-2">
        <div>
          <p className="text-xs text-slate-500">Session</p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-slate-200">
            {session.id.slice(0, 8).toUpperCase()}
          </p>
        </div>
        <StatusBadge severity={STATUS_TO_SEVERITY[session.status]} size="sm" />
      </div>

      {/* Stats */}
      <div className="grid grid-cols-3 gap-2 text-center">
        <div className="rounded-lg bg-slate-900/40 px-2 py-1.5">
          <p className="text-lg font-bold text-slate-100">{session.eventCount}</p>
          <p className="text-xs text-slate-500">Events</p>
        </div>
        <div className="rounded-lg bg-slate-900/40 px-2 py-1.5">
          <p className="text-lg font-bold text-orange-400">{session.flaggedCount}</p>
          <p className="text-xs text-slate-500">Flagged</p>
        </div>
        <div className="rounded-lg bg-slate-900/40 px-2 py-1.5">
          <p className="text-sm font-bold text-slate-100">
            {formatDuration(session.startedAt, session.endedAt)}
          </p>
          <p className="text-xs text-slate-500">Duration</p>
        </div>
      </div>

      {/* Footer */}
      <div className="mt-3 flex items-center gap-1 text-xs text-slate-500">
        <Clock className="h-3 w-3" />
        <span>{formatDate(session.startedAt)}</span>
        {session.status === 'active' && (
          <span className="ml-auto flex items-center gap-1 text-emerald-400">
            <Activity className="h-3 w-3" />
            Live
          </span>
        )}
        {session.status === 'flagged' && (
          <span className="ml-auto flex items-center gap-1 text-orange-400">
            <AlertTriangle className="h-3 w-3" />
            Flagged
          </span>
        )}
      </div>
    </button>
  );
};

export default SessionCard;
