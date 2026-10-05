/**
 * HistoryPage.tsx
 * ───────────────
 * Paginated historical session browser backed by GET /history/sessions.
 * Filters and current page are kept in the URL so the browser back button
 * restores state when returning from a detail view.
 */

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { RefreshCw, Trash2, ChevronLeft, ChevronRight, Database, AlertCircle } from 'lucide-react';
import {
  listHistorySessions,
  deleteHistorySession,
  type HistorySession,
} from '../services/history.service';
import { ApiError } from '../services/http';

// ── Constants ─────────────────────────────────────────────────────────────────

const PAGE_SIZE = 20;

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmtDate(iso: string | null): string {
  if (!iso) return '—';
  try {
    return new Intl.DateTimeFormat('en-GB', {
      dateStyle: 'short',
      timeStyle: 'short',
    }).format(new Date(iso));
  } catch {
    return iso;
  }
}

function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

function actionColor(action: string): string {
  switch (action) {
    case 'allow': return 'text-emerald-400';
    case 'warn': return 'text-amber-400';
    case 'mute': return 'text-orange-400';
    case 'mask': return 'text-violet-400';
    case 'flag': return 'text-red-400';
    default: return 'text-white/40';
  }
}

// ── Session row ───────────────────────────────────────────────────────────────

function SessionRow({
  session,
  onDelete,
}: {
  session: HistorySession;
  onDelete: (id: string) => void;
}) {
  const navigate = useNavigate();
  const [deleting, setDeleting] = useState(false);

  const handleDelete = async (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!confirm(`Permanently delete session ${session.session_id.slice(0, 12)}…? This cannot be undone.`)) return;
    setDeleting(true);
    try {
      await deleteHistorySession(session.session_id);
      onDelete(session.session_id);
    } catch {
      alert('Failed to delete session. Please try again.');
      setDeleting(false);
    }
  };

  return (
    <tr
      onClick={() => navigate(`/history/${session.session_id}`)}
      className="group cursor-pointer border-b border-white/4 transition-colors hover:bg-white/3"
    >
      <td className="px-6 py-3.5">
        <span className="font-mono text-sm font-semibold text-white">
          {session.session_id.slice(0, 14)}…
        </span>
      </td>
      <td className="px-6 py-3.5 tabular-nums text-xs text-white/50">
        {fmtDate(session.created_at)}
      </td>
      <td className="px-6 py-3.5 tabular-nums text-xs text-white/50">
        {session.ended_at ? fmtDate(session.ended_at) : (
          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-400">Live</span>
        )}
      </td>
      <td className="px-6 py-3.5 tabular-nums text-xs text-white/70">
        {session.chunks_produced}
      </td>
      <td className="px-6 py-3.5 tabular-nums text-xs text-white/70">
        {session.speech_chunks}
      </td>
      <td className="px-6 py-3.5 text-xs text-white/40">
        {fmtBytes(session.bytes_received)}
      </td>
      <td className="px-6 py-3.5">
        <span
          className={`rounded px-2 py-0.5 text-xs font-medium uppercase tracking-wider ${
            session.is_active
              ? 'bg-emerald-500/15 text-emerald-400'
              : 'bg-white/6 text-white/35'
          }`}
        >
          {session.is_active ? 'Active' : 'Ended'}
        </span>
      </td>
      <td className="px-4 py-3.5">
        <button
          id={`delete-session-${session.session_id}`}
          onClick={handleDelete}
          disabled={deleting}
          aria-label={`Delete session ${session.session_id}`}
          className="rounded p-1.5 text-white/20 opacity-0 transition group-hover:opacity-100 hover:bg-red-500/15 hover:text-red-400 disabled:opacity-40"
        >
          {deleting ? (
            <span className="h-3.5 w-3.5 animate-spin rounded-full border border-white/30 border-t-white" />
          ) : (
            <Trash2 className="h-3.5 w-3.5" />
          )}
        </button>
      </td>
    </tr>
  );
}

// ── Page skeleton ─────────────────────────────────────────────────────────────

function SkeletonRows() {
  return (
    <>
      {Array.from({ length: 5 }).map((_, i) => (
        <tr key={i} className="border-b border-white/4">
          {Array.from({ length: 8 }).map((_, j) => (
            <td key={j} className="px-6 py-3.5">
              <div className="h-3 animate-pulse rounded bg-white/6" style={{ width: `${60 + j * 10}%` }} />
            </td>
          ))}
        </tr>
      ))}
    </>
  );
}

// ── Page ─────────────────────────────────────────────────────────────────────

const HistoryPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const page = Math.max(1, Number(searchParams.get('page') ?? '1'));

  const [sessions, setSessions] = useState<HistorySession[]>([]);
  const [total, setTotal] = useState(0);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const fetchSessions = useCallback(async (p: number) => {
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;

    setIsLoading(true);
    setError(null);

    try {
      const data = await listHistorySessions({
        limit: PAGE_SIZE,
        offset: (p - 1) * PAGE_SIZE,
      });
      if (!ac.signal.aborted) {
        setSessions(data.sessions);
        setTotal(data.total);
      }
    } catch (err) {
      if (!ac.signal.aborted) {
        const msg =
          err instanceof ApiError
            ? err.message
            : 'Failed to load sessions. Check your connection.';
        setError(msg);
      }
    } finally {
      if (!ac.signal.aborted) setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchSessions(page);
    return () => abortRef.current?.abort();
  }, [page, fetchSessions]);

  const setPage = (p: number) =>
    setSearchParams((prev) => { prev.set('page', String(p)); return prev; }, { replace: true });

  const handleDeleted = (id: string) => {
    setSessions((prev) => prev.filter((s) => s.session_id !== id));
    setTotal((n) => n - 1);
    // If the page becomes empty and there are more pages, step back
    if (sessions.length === 1 && page > 1) setPage(page - 1);
  };

  const totalPages = Math.ceil(total / PAGE_SIZE);

  return (
    <div className="flex flex-col gap-0">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/6 px-8 py-5">
        <div>
          <h1 className="text-2xl font-black text-white">Session History</h1>
          <p className="mt-0.5 text-xs font-medium tracking-widest text-white/30">
            {total > 0 ? `${total} SESSIONS TOTAL` : 'MODERATION RUN LOG'}
          </p>
        </div>
        <button
          id="refresh-history-button"
          onClick={() => fetchSessions(page)}
          disabled={isLoading}
          aria-label="Refresh session list"
          className="flex items-center gap-1.5 rounded-md border border-white/10 px-3 py-1.5 text-xs text-white/40 transition hover:border-white/20 hover:text-white/70 disabled:opacity-40"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? 'animate-spin' : ''}`} />
        </button>
      </div>

      {/* Error */}
      {error && (
        <div className="mx-8 mt-4 flex items-center gap-2 rounded-lg border border-red-500/20 bg-red-950/30 px-4 py-2.5 text-xs text-red-400">
          <AlertCircle className="h-3.5 w-3.5 shrink-0" />
          {error}
          <button
            onClick={() => fetchSessions(page)}
            className="ml-auto text-red-300 underline underline-offset-2 hover:no-underline"
          >
            Retry
          </button>
        </div>
      )}

      {/* Empty state */}
      {!isLoading && !error && sessions.length === 0 && (
        <div className="flex flex-col items-center gap-4 py-20 text-center">
          <Database className="h-8 w-8 text-white/15" />
          <p className="text-sm text-white/25">No sessions recorded yet.</p>
          <Link
            to="/console"
            className="rounded-md bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            Start Live Console
          </Link>
        </div>
      )}

      {/* Table */}
      {(isLoading || sessions.length > 0) && (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-white/6">
                {['SESSION ID', 'STARTED', 'ENDED', 'CHUNKS', 'SPEECH', 'DATA', 'STATUS', ''].map(
                  (col) => (
                    <th
                      key={col}
                      className="px-6 py-2.5 text-left text-xs font-medium tracking-widest text-white/25"
                    >
                      {col}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {isLoading ? (
                <SkeletonRows />
              ) : (
                sessions.map((s) => (
                  <SessionRow key={s.session_id} session={s} onDelete={handleDeleted} />
                ))
              )}
            </tbody>
          </table>
        </div>
      )}

      {/* Pagination */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between border-t border-white/6 px-8 py-3">
          <p className="text-xs text-white/30">
            Page {page} of {totalPages}
          </p>
          <div className="flex gap-1">
            <button
              id="history-prev-page"
              onClick={() => setPage(page - 1)}
              disabled={page <= 1}
              className="flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-xs text-white/40 transition hover:border-white/20 hover:text-white/70 disabled:opacity-30"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <button
              id="history-next-page"
              onClick={() => setPage(page + 1)}
              disabled={page >= totalPages}
              className="flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-xs text-white/40 transition hover:border-white/20 hover:text-white/70 disabled:opacity-30"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default HistoryPage;
