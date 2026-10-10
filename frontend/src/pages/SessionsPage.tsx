import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Plus, RefreshCw } from 'lucide-react';
import { useSessionContext } from '../context/SessionContext';
import type { Session } from '../types';
import { formatTimestamp } from '../utils/formatters';


// ─── Session Row ──────────────────────────────────────────────────────────────

function SessionRow({ session }: { session: Session }) {
  const navigate = useNavigate();
  // GET /sessions reports live stream stats, not decision counts: show "—"
  // instead of a fake 0 % until counts are known.
  const hasCounts = session.eventCount > 0;
  const maxRisk = Math.round((session.flaggedCount / Math.max(session.eventCount, 1)) * 100);

  return (
    <tr
      onClick={() => navigate(`/sessions/${session.id}`)}
      className="cursor-pointer border-b border-white/4 transition-colors hover:bg-white/3"
    >
      <td className="px-6 py-3.5">
        <span className="font-semibold text-white">{session.id.slice(0, 14)}</span>
      </td>
      <td className="px-6 py-3.5 text-white/50">Live Speaker</td>
      <td className="px-6 py-3.5 tabular-nums text-white/50">
        {formatTimestamp(session.startedAt)}
      </td>
      <td className="px-6 py-3.5 tabular-nums text-white/70">{hasCounts ? session.eventCount : '—'}</td>
      <td className="px-6 py-3.5 tabular-nums">
        {!hasCounts ? (
          <span className="text-white/30">—</span>
        ) : (
          <span
            className={`font-semibold ${
              maxRisk > 60 ? 'text-red-400' : maxRisk > 30 ? 'text-amber-400' : 'text-emerald-400'
            }`}
          >
            {maxRisk}%
          </span>
        )}
      </td>
      <td className="px-6 py-3.5">
        <span
          className={`rounded px-2 py-0.5 text-xs font-medium uppercase tracking-wider ${
            session.status === 'active'
              ? 'bg-emerald-500/15 text-emerald-400'
              : session.status === 'flagged'
                ? 'bg-red-500/15 text-red-400'
                : 'bg-white/8 text-white/40'
          }`}
        >
          {session.status}
        </span>
      </td>
    </tr>
  );
}

// ─── Page ─────────────────────────────────────────────────────────────────────

const SessionsPage: React.FC = () => {
  const { sessions, activeSession, isLoading, error, startSession, refresh } =
    useSessionContext();

  return (
    <div className="flex flex-col gap-0">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/6 px-8 py-5">
        <div>
          <h1 className="text-2xl font-black text-white">Sessions</h1>
          <p className="mt-0.5 text-xs font-medium tracking-widest text-white/30">
            HISTORY · REPLAY PAST MODERATION RUNS
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            id="refresh-sessions-button"
            onClick={refresh}
            disabled={isLoading}
            className="flex items-center gap-1.5 rounded-md border border-white/10 px-3 py-1.5 text-xs text-white/40 transition hover:border-white/20 hover:text-white/70 disabled:opacity-40"
            aria-label="Refresh sessions"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? 'animate-spin' : ''}`} />
          </button>
          {!activeSession && (
            <button
              id="new-session-button"
              onClick={startSession}
              disabled={isLoading}
              className="flex items-center gap-1.5 rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" />
              New Session
            </button>
          )}
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="mx-8 mt-4 rounded-lg border border-red-500/20 bg-red-950/30 px-4 py-2.5 text-xs text-red-400">
          {error}
        </div>
      )}

      {/* Table */}
      {sessions.length === 0 && !isLoading ? (
        <div className="flex flex-col items-center gap-4 py-20 text-center">
          <p className="text-sm text-white/25">
            No live sessions. Past sessions and their decisions are in{' '}
            <Link to="/history" className="text-indigo-400 hover:underline">History</Link>.
          </p>
          <button
            onClick={startSession}
            className="rounded-md bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            Start your first session
          </button>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-white/6">
                {['LABEL', 'SPEAKER', 'STARTED', 'UTT.', 'MAX RISK', 'STATUS'].map((col) => (
                  <th
                    key={col}
                    className="px-6 py-2.5 text-left text-xs font-medium tracking-widest text-white/25"
                  >
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sessions.map((session) => (
                <SessionRow key={session.id} session={session} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};

export default SessionsPage;
