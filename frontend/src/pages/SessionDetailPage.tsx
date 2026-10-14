import React, { useEffect, useMemo, useState } from 'react';
import { usePrefersReducedMotion } from '../hooks/usePrefersReducedMotion';
import { useParams, Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { eventsApi, sessionApi } from '../services/api.service';
import type {
  Session,
  ModerationEvent,
  ChartDataPoint,
} from '../types';

import {
  formatDate,
  formatDuration,
  formatTimestamp,
  EMOTION_EMOJI,
  SEVERITY_COLORS,
  SEVERITY_LABELS,
} from '../utils/formatters';
import {
  BarChart,
  Bar,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  ResponsiveContainer,
} from 'recharts';

import { EMOTION_COLORS, toxicityScore } from '../utils/formatters';
import type { Emotion } from '../types';

// ─── Helpers ─────────────────────────────────────────────────────────────────

function buildStats(events: ModerationEvent[]) {
  return events.reduce(
    (acc, e) => {
      acc.total++;
      if (e.severity === 'safe') acc.safe++;
      if (e.severity === 'warn') acc.warned++;
      if (e.severity === 'flag') acc.flagged++;
      if (e.severity === 'mute') acc.muted++;
      return acc;
    },
    { total: 0, safe: 0, warned: 0, flagged: 0, muted: 0 },
  );
}

const TOOLTIP_STYLE = {
  contentStyle: {
    background: '#0a0a0a',
    border: '1px solid rgba(255,255,255,0.08)',
    borderRadius: '6px',
    fontSize: '11px',
    color: '#e2e8f0',
  },
};

// ─── Utterance Row ────────────────────────────────────────────────────────────

function UtteranceRow({ event }: { event: ModerationEvent }) {
  return (
    <tr className="border-b border-white/4 transition-colors hover:bg-white/2">
      <td className="px-5 py-3 tabular-nums text-xs text-white/50">
        {formatTimestamp(event.timestamp)}
      </td>
      <td className="px-5 py-3">
        <div className="flex items-center gap-2">
          <span>{EMOTION_EMOJI[event.emotion.emotion]}</span>
          <span className="text-xs text-white/60 capitalize">{event.emotion.emotion}</span>
        </div>
      </td>
      <td className="max-w-xs px-5 py-3">
        {event.transcript ? (
          <span className="text-sm text-white/70">"{event.transcript}"</span>
        ) : (
          <span className="text-xs italic text-white/50">[audio only]</span>
        )}
      </td>
      <td className="px-5 py-3 tabular-nums text-xs">
        <span
          className={
            toxicityScore(event.toxicity) > 0.6
              ? 'text-red-400'
              : toxicityScore(event.toxicity) > 0.3
                ? 'text-amber-400'
                : 'text-emerald-400'
          }
        >
          {Math.round(toxicityScore(event.toxicity) * 100)}%
        </span>
      </td>
      <td className="px-5 py-3">
        <span className={`text-xs font-medium uppercase tracking-wider ${SEVERITY_COLORS[event.severity]}`}>
          {SEVERITY_LABELS[event.severity]}
        </span>
      </td>
    </tr>
  );
}

// ─── Page ─────────────────────────────────────────────────────────────────────

const SessionDetailPage: React.FC = () => {
  const reducedMotion = usePrefersReducedMotion();
  const { id } = useParams<{ id: string }>();

  const [session, setSession] = useState<Session | null>(null);
  const [events, setEvents] = useState<ModerationEvent[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [eventsError, setEventsError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    setIsLoading(true);
    setError(null);
    setEventsError(null);
    Promise.all([sessionApi.get(id), eventsApi.list(id)]).then(
      ([sessionRes, eventsRes]) => {
        if (cancelled) return;
        setIsLoading(false);
        if (sessionRes.success) setSession(sessionRes.data);
        else setError(sessionRes.error.message);
        if (eventsRes.success) setEvents(eventsRes.data);
        else setEventsError(eventsRes.error.message);
      },
    );
    return () => {
      cancelled = true;
    };
  }, [id]);

  const stats = useMemo(() => buildStats(events), [events]);

  const toxicityTimeline = useMemo<ChartDataPoint[]>(
    () =>
      // GET /sessions/{id}/events is oldest first.
      events.map((e, i) => ({
        time: String(i + 1),
        value: Math.round(toxicityScore(e.toxicity) * 100),
      })),
    [events],
  );

  const emotionDist = useMemo(() => {
    const counts: Partial<Record<Emotion, number>> = {};
    events.forEach((e) => {
      counts[e.emotion.emotion] = (counts[e.emotion.emotion] ?? 0) + 1;
    });
    return Object.entries(counts).map(([emotion, count]) => ({
      emotion,
      count,
      color: EMOTION_COLORS[emotion as Emotion],
    }));
  }, [events]);

  if (isLoading) {
    return (
      <div className="flex h-64 items-center justify-center">
        <p className="text-sm text-white/50">Loading session…</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex flex-col items-center gap-4 py-20 text-center">
        <p className="text-sm text-red-400">{error}</p>
        <Link to="/sessions" className="text-xs text-indigo-400 hover:underline">
          ← Back to Sessions
        </Link>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-0">
      {/* Header */}
      <div className="flex items-center gap-5 border-b border-white/6 px-8 py-5">
        <Link
          to="/sessions"
          className="flex items-center gap-1.5 text-xs text-white/50 transition hover:text-white/70"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Sessions
        </Link>
        <span className="text-white/50">|</span>
        <div>
          <h1 className="font-mono text-xl font-black text-white">
            {id?.toUpperCase()}
          </h1>
          {session && (
            <p className="mt-0.5 text-xs text-white/50">
              {session.status === 'active' ? 'Live' : 'Ended'} ·{' '}
              {events.length > 0 && (
                <>
                  {formatDate(events[0].timestamp)} ·{' '}
                  {formatDuration(events[0].timestamp, events[events.length - 1].timestamp)} ·{' '}
                </>
              )}
              {events.length} decisions
            </p>
          )}
        </div>
      </div>

      {eventsError && (
        <div
          role="alert"
          className="mx-8 mt-4 rounded-lg border border-red-500/20 bg-red-950/20 px-4 py-2.5 text-xs text-red-300"
        >
          Could not load this session's decisions: {eventsError}
        </div>
      )}

      {/* Stat Row */}
      <div className="grid grid-cols-5 divide-x divide-white/6 border-b border-white/6">
        {[
          { label: 'TOTAL', value: stats.total, color: 'text-white' },
          { label: 'ALLOWED', value: stats.safe, color: 'text-emerald-400' },
          { label: 'WARNED', value: stats.warned, color: stats.warned ? 'text-amber-400' : 'text-white' },
          { label: 'FLAGGED', value: stats.flagged, color: stats.flagged ? 'text-orange-400' : 'text-white' },
          { label: 'MUTED', value: stats.muted, color: stats.muted ? 'text-red-400' : 'text-white' },
        ].map(({ label, value, color }) => (
          <div key={label} className="px-6 py-4">
            <p className="text-xs font-medium tracking-widest text-white/50">{label}</p>
            <p className={`mt-1 text-3xl font-black tabular-nums ${color}`}>{value}</p>
          </div>
        ))}
      </div>

      {/* Charts */}
      {events.length > 0 && (
        <div className="grid grid-cols-2 divide-x divide-white/6 border-b border-white/6">
          <div className="px-8 py-6">
            <p className="mb-4 text-xs font-medium tracking-widest text-white/60">
              TOXICITY TIMELINE
            </p>
            <ResponsiveContainer width="100%" height={160}>
              <AreaChart data={toxicityTimeline} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                <defs>
                  <linearGradient id="toxGrad2" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.2} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis dataKey="time" tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                <Tooltip {...TOOLTIP_STYLE} formatter={(v) => [`${Number(v)}%`, 'Toxicity']} />

                <Area isAnimationActive={!reducedMotion} type="monotone" dataKey="value" stroke="#3b82f6" strokeWidth={1.5} fill="url(#toxGrad2)" dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <div className="px-8 py-6">
            <p className="mb-4 text-xs font-medium tracking-widest text-white/60">
              EMOTION DISTRIBUTION
            </p>
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={emotionDist} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis dataKey="emotion" tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                <YAxis tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                <Tooltip {...TOOLTIP_STYLE} />
                <Bar isAnimationActive={!reducedMotion} dataKey="count" radius={[2, 2, 0, 0]}>
                  {emotionDist.map((e) => (
                    <Cell key={e.emotion} fill={e.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Utterance Table */}
      <div>
        <div className="border-b border-white/6 px-8 py-3">
          <p className="text-xs font-medium tracking-widest text-white/60">
            UTTERANCES ({events.length})
          </p>
        </div>

        {events.length === 0 ? (
          <div className="flex h-32 items-center justify-center">
            <p className="text-sm text-white/50">No utterances recorded in this session.</p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-white/6">
                  {['TIME', 'EMOTION', 'TRANSCRIPT', 'TOXICITY', 'SEVERITY'].map((col) => (
                    <th
                      key={col}
                      className="px-5 py-2.5 text-left text-xs font-medium tracking-widest text-white/50"
                    >
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {events.map((event) => (
                  <UtteranceRow key={event.id} event={event} />
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};

export default SessionDetailPage;
