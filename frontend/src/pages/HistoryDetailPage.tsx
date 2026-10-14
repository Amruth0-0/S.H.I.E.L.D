/**
 * HistoryDetailPage.tsx
 * ─────────────────────
 * Shows metadata and paginated decisions for a historical session.
 * Reuses the decision table from a standalone presentational layer.
 */

import React, { useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, AlertCircle } from 'lucide-react';
import {
  getHistorySession,
  listHistoryDecisions,
  type HistorySession,
  type HistoryDecision,
} from '../services/history.service';
import { ApiError } from '../services/http';
import { labelToxicityScore } from '../utils/formatters';

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmtDate(iso: string | null): string {
  if (!iso) return '—';
  try {
    return new Intl.DateTimeFormat('en-GB', {
      dateStyle: 'medium',
      timeStyle: 'medium',
    }).format(new Date(iso));
  } catch {
    return iso;
  }
}

function fmtMs(ms: number): string {
  return `${ms.toFixed(0)} ms`;
}

const ACTION_COLORS: Record<string, string> = {
  allow: 'bg-emerald-500/15 text-emerald-400',
  warn:  'bg-amber-500/15 text-amber-400',
  mute:  'bg-red-500/15 text-red-400',
  mask:  'bg-purple-500/15 text-purple-400',
  flag:  'bg-orange-500/15 text-orange-400',
};

// ── Decision row ──────────────────────────────────────────────────────────────

function DecisionRow({ d }: { d: HistoryDecision }) {
  const actionCls = ACTION_COLORS[d.action] ?? 'bg-white/6 text-white/60';
  const tox = labelToxicityScore(d.toxicity_label, d.toxicity_confidence);
  return (
    <tr className="border-b border-white/4 text-xs hover:bg-white/2">
      <td className="px-5 py-3 tabular-nums text-white/50">
        {new Date(d.timestamp * 1000).toLocaleTimeString()}
      </td>
      <td className="px-5 py-3">
        <span className={`rounded px-1.5 py-0.5 font-semibold uppercase tracking-wide ${actionCls}`}>
          {d.action}
        </span>
      </td>
      <td className="px-5 py-3 text-white/50 capitalize">{d.emotion}</td>
      <td className="max-w-xs truncate px-5 py-3 text-white/60">
        {d.transcript || <span className="italic text-white/50">[no transcript]</span>}
      </td>
      <td className="px-5 py-3 tabular-nums">
        <span
          className={
            tox > 0.6
              ? 'text-red-400'
              : tox > 0.3
                ? 'text-amber-400'
                : 'text-emerald-400'
          }
        >
          {Math.round(tox * 100)}%
        </span>
      </td>
      <td className="px-5 py-3 tabular-nums text-white/50">{fmtMs(d.total_latency_ms)}</td>
      <td className="max-w-xs truncate px-5 py-3 text-white/50">{d.reason}</td>
    </tr>
  );
}

// ── Page ─────────────────────────────────────────────────────────────────────

const DECISION_PAGE_SIZE = 50;

const HistoryDetailPage: React.FC = () => {
  const { id: sessionId } = useParams<{ id: string }>();

  const [session, setSession] = useState<HistorySession | null>(null);
  const [decisions, setDecisions] = useState<HistoryDecision[]>([]);
  const [total, setTotal] = useState(0);
  const [decPage, setDecPage] = useState(0); // 0-indexed offset pages
  const [isLoadingSession, setIsLoadingSession] = useState(true);
  const [isLoadingDecisions, setIsLoadingDecisions] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notFound, setNotFound] = useState(false);

  const decAbortRef = useRef<AbortController | null>(null);

  // Load session metadata
  useEffect(() => {
    if (!sessionId) return;
    setIsLoadingSession(true);
    getHistorySession(sessionId)
      .then((res) => {
        setSession(res.session);
        setIsLoadingSession(false);
      })
      .catch((err) => {
        setIsLoadingSession(false);
        if (err instanceof ApiError && err.status === 404) {
          setNotFound(true);
        } else {
          setError(err instanceof ApiError ? err.message : 'Failed to load session.');
        }
      });
  }, [sessionId]);

  // Load decisions page
  useEffect(() => {
    if (!sessionId) return;
    decAbortRef.current?.abort();
    const ac = new AbortController();
    decAbortRef.current = ac;

    setIsLoadingDecisions(true);
    listHistoryDecisions(sessionId, DECISION_PAGE_SIZE, decPage * DECISION_PAGE_SIZE)
      .then((res) => {
        if (!ac.signal.aborted) {
          setDecisions(res.decisions);
          setTotal(res.total);
        }
      })
      .catch((err) => {
        if (!ac.signal.aborted && !(err instanceof ApiError && err.status === 404)) {
          setError(err instanceof ApiError ? err.message : 'Failed to load decisions.');
        }
      })
      .finally(() => { if (!ac.signal.aborted) setIsLoadingDecisions(false); });

    return () => ac.abort();
  }, [sessionId, decPage]);

  // ── Render states ─────────────────────────────────────────────────────────

  if (notFound) {
    return (
      <div className="flex flex-col items-center gap-4 py-20 text-center">
        <p className="text-sm text-red-400">Session not found or has been deleted.</p>
        <Link to="/history" className="text-xs text-indigo-400 hover:underline">
          ← Back to History
        </Link>
      </div>
    );
  }

  if (isLoadingSession) {
    return (
      <div className="flex h-64 items-center justify-center">
        <p className="text-sm text-white/50 animate-pulse">Loading session…</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex flex-col items-center gap-4 py-20">
        <div className="flex items-center gap-2 text-sm text-red-400">
          <AlertCircle className="h-4 w-4" />
          {error}
        </div>
        <Link to="/history" className="text-xs text-indigo-400 hover:underline">
          ← Back to History
        </Link>
      </div>
    );
  }

  const totalDecPages = Math.ceil(total / DECISION_PAGE_SIZE);

  return (
    <div className="flex flex-col gap-0">
      {/* Header */}
      <div className="flex items-center gap-5 border-b border-white/6 px-8 py-5">
        <Link
          to="/history"
          className="flex items-center gap-1.5 text-xs text-white/50 transition hover:text-white/70"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          History
        </Link>
        <span className="text-white/50">|</span>
        <div>
          <h1 className="font-mono text-lg font-black text-white">
            {sessionId?.slice(0, 22)}…
          </h1>
          {session && (
            <p className="mt-0.5 text-xs text-white/50">
              Started {fmtDate(session.created_at)}
              {session.ended_at && ` · Ended ${fmtDate(session.ended_at)}`}
            </p>
          )}
        </div>
      </div>

      {/* Stats row */}
      {session && (
        <div className="grid grid-cols-4 divide-x divide-white/6 border-b border-white/6 md:grid-cols-5">
          {[
            { label: 'DECISIONS', value: total },
            { label: 'CHUNKS', value: session.chunks_produced },
            { label: 'SPEECH', value: session.speech_chunks },
            { label: 'DROPPED', value: session.dropped_chunks, danger: session.dropped_chunks > 0 },
            {
              label: 'DATA',
              value:
                session.bytes_received < 1024
                  ? `${session.bytes_received}B`
                  : `${(session.bytes_received / 1024).toFixed(1)}KB`,
            },
          ].map(({ label, value, danger }) => (
            <div key={label} className="px-6 py-4">
              <p className="text-xs font-medium tracking-widest text-white/50">{label}</p>
              <p
                className={`mt-1 text-2xl font-black tabular-nums ${
                  danger ? 'text-amber-400' : 'text-white'
                }`}
              >
                {value}
              </p>
            </div>
          ))}
        </div>
      )}

      {/* Decisions table */}
      <div className="border-b border-white/6 px-8 py-3">
        <p className="text-xs font-medium tracking-widest text-white/60">
          MODERATION DECISIONS ({total})
        </p>
      </div>

      {isLoadingDecisions ? (
        <div className="flex h-32 items-center justify-center">
          <p className="text-xs text-white/50 animate-pulse">Loading decisions…</p>
        </div>
      ) : decisions.length === 0 ? (
        <div className="flex h-32 items-center justify-center">
          <p className="text-sm text-white/50">No decisions recorded for this session.</p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-white/6">
                {['TIME', 'ACTION', 'EMOTION', 'TRANSCRIPT', 'TOXICITY', 'LATENCY', 'REASON'].map(
                  (col) => (
                    <th
                      key={col}
                      className="px-5 py-2.5 text-left text-xs font-medium tracking-widest text-white/50"
                    >
                      {col}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {decisions.map((d) => (
                <DecisionRow key={d.id} d={d} />
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Decision pagination */}
      {totalDecPages > 1 && (
        <div className="flex items-center justify-between border-t border-white/6 px-8 py-3">
          <p className="text-xs text-white/50">
            Page {decPage + 1} of {totalDecPages}
          </p>
          <div className="flex gap-1">
            <button
              id="history-detail-prev"
              disabled={decPage === 0}
              onClick={() => setDecPage((p) => p - 1)}
              className="rounded border border-white/10 px-2.5 py-1 text-xs text-white/60 transition hover:border-white/20 hover:text-white/70 disabled:opacity-30"
            >
              Prev
            </button>
            <button
              id="history-detail-next"
              disabled={decPage >= totalDecPages - 1}
              onClick={() => setDecPage((p) => p + 1)}
              className="rounded border border-white/10 px-2.5 py-1 text-xs text-white/60 transition hover:border-white/20 hover:text-white/70 disabled:opacity-30"
            >
              Next
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default HistoryDetailPage;
