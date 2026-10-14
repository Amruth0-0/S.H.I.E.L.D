import React, { useMemo } from 'react';
import { usePrefersReducedMotion } from '../hooks/usePrefersReducedMotion';
import { RefreshCw } from 'lucide-react';
import {
  LineChart, Line,
  BarChart, Bar,
  XAxis, YAxis,
  CartesianGrid, Tooltip,
  Cell, Legend,
  ResponsiveContainer,
} from 'recharts';

import { useModerationContext } from '../context/ModerationContext';
import { useAnalytics } from '../hooks/useAnalytics';
import type { Emotion } from '../types';
import { ACTION_HEX, ACTION_TEXT_COLORS, EMOTION_COLORS, toxicityScore } from '../utils/formatters';
import DemoDataNote from '../components/DemoDataNote';

/** Stacked-bar order and colours per backend action (flag = flag_for_review). */
const ACTION_COLORS = {
  allow: ACTION_HEX.allow,
  warn: ACTION_HEX.warn,
  mask: ACTION_HEX.mask,
  mute: ACTION_HEX.mute,
  flag: ACTION_HEX.flag,
} as const;

function pct(value: number | null): string {
  return value == null || Number.isNaN(value) ? '—' : `${Math.round(value * 100)}%`;
}


// ─── Stat Cell ────────────────────────────────────────────────────────────────

function StatCell({
  label,
  value,
  valueColor = 'text-white',
}: {
  label: string;
  value: number | string;
  valueColor?: string;
}) {
  return (
    <div className="border border-white/6 bg-white/3 px-6 py-4">
      <p className="text-xs font-medium tracking-widest text-white/50">{label}</p>
      <p className={`mt-1 text-3xl font-black tabular-nums ${valueColor}`}>{value}</p>
    </div>
  );
}

const AnalyticsPage: React.FC = () => {
  const reducedMotion = usePrefersReducedMotion();
  // Persisted, cross-session aggregates from /analytics/* …
  const { totals, daily, sessions, isLoading, hasLoaded, error, lastUpdated, refresh } = useAnalytics(30_000);
  // … and the live feed of the current browser session for per-event charts.
  const { events } = useModerationContext();

  const topSessions = useMemo(
    () =>
      sessions
        .filter((s) => s.total_decisions > 0)
        .sort((a, b) => b.total_decisions - a.total_decisions)
        .slice(0, 10),
    [sessions],
  );

  // Toxicity timeline — last 50 events
  const toxicityTimeline = useMemo(
    () =>
      [...events]
        .slice(0, 50)
        .reverse()
        .map((e, i) => ({
          i: i + 1,
          toxicity: Math.round(toxicityScore(e.toxicity) * 100),
        })),
    [events],
  );

  // Emotion distribution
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

  // Flagged categories (toxicity labels on non-safe events)
  const flaggedCategories = useMemo(() => {
    const counts: Record<string, number> = {};
    events
      .filter((e) => e.severity !== 'safe')
      .forEach((e) => {
        const label = e.toxicity.label.replace(/_/g, ' ').toLowerCase();
        counts[label] = (counts[label] ?? 0) + 1;
      });
    return Object.entries(counts).sort((a, b) => b[1] - a[1]);
  }, [events]);

  const tooltipStyle = {
    contentStyle: {
      background: '#0a0a0a',
      border: '1px solid rgba(255,255,255,0.08)',
      borderRadius: '6px',
      fontSize: '11px',
      color: '#e2e8f0',
    },
  };

  return (
    <div className="flex flex-col gap-0">
      <DemoDataNote />
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/6 px-8 py-5">
        <div>
          <h1 className="text-2xl font-black text-white">Analytics</h1>
          <p className="mt-0.5 text-xs font-medium tracking-widest text-white/50">
            PERSISTED MODERATION METRICS · AUTO-REFRESH 30S
            {lastUpdated && ` · UPDATED ${lastUpdated.toLocaleTimeString()}`}
          </p>
        </div>
        <button
          id="analytics-refresh-button"
          onClick={() => void refresh()}
          disabled={isLoading}
          className="flex items-center gap-1.5 rounded-md border border-white/10 px-3 py-1.5 text-xs text-white/60 transition hover:border-white/20 hover:text-white/70 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="mx-8 mt-4 rounded-lg border border-red-500/20 bg-red-950/20 px-4 py-2.5 text-xs text-red-300"
        >
          Could not load analytics: {error}
          {hasLoaded && lastUpdated && (
            <span className="text-red-300/60"> Showing data from {lastUpdated.toLocaleTimeString()}.</span>
          )}
        </div>
      )}

      {!hasLoaded ? (
        <div className="flex h-40 items-center justify-center border-b border-white/6">
          <p className="text-sm text-white/50" role={isLoading ? 'status' : undefined}>
            {isLoading
              ? 'Loading analytics…'
              : 'Analytics are unavailable until the backend responds. Use Refresh to try again.'}
          </p>
        </div>
      ) : (
        <>
        {/* Stat Row (from /analytics/trends/totals and /analytics/sessions/summary) */}
        <div className="grid grid-cols-3 divide-x divide-white/6 border-b border-white/6 md:grid-cols-7">
          <StatCell label="SESSIONS" value={sessions.length} />
          <StatCell label="DECISIONS" value={totals.total} />
          <StatCell label="ALLOWED" value={totals.allow} valueColor={ACTION_TEXT_COLORS.allow} />
          <StatCell label="WARNED" value={totals.warn} valueColor={totals.warn > 0 ? ACTION_TEXT_COLORS.warn : 'text-white'} />
          <StatCell label="MASKED" value={totals.mask} valueColor={totals.mask > 0 ? ACTION_TEXT_COLORS.mask : 'text-white'} />
          <StatCell label="MUTED" value={totals.mute} valueColor={totals.mute > 0 ? ACTION_TEXT_COLORS.mute : 'text-white'} />
          <StatCell label="FLAGGED" value={totals.flag} valueColor={totals.flag > 0 ? ACTION_TEXT_COLORS.flag : 'text-white'} />
        </div>

        {/* Persisted trend + per-session summary */}
        {totals.total === 0 ? (
          <div className="flex h-40 items-center justify-center border-b border-white/6">
            <p className="text-sm text-white/50">
              No persisted decisions yet. Start a live session or upload audio to see trends here.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 divide-x divide-white/6 border-b border-white/6 md:grid-cols-2">
            <div className="px-8 py-6">
              <p className="mb-4 text-xs font-medium tracking-widest text-white/60">DECISIONS PER DAY</p>
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={daily} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                  <XAxis dataKey="date" tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <Tooltip {...tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: 10 }} />
                  {(Object.keys(ACTION_COLORS) as (keyof typeof ACTION_COLORS)[]).map((action) => (
                    <Bar isAnimationActive={!reducedMotion} key={action} dataKey={action} stackId="actions" fill={ACTION_COLORS[action]} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="px-8 py-6">
              <p className="mb-4 text-xs font-medium tracking-widest text-white/60">TOP SESSIONS</p>
              <table className="w-full text-left text-xs">
                <thead className="text-white/50">
                  <tr>
                    <th className="pb-2 font-medium">Session</th>
                    <th className="pb-2 text-right font-medium">Decisions</th>
                    <th className="pb-2 text-right font-medium">Avg toxicity</th>
                    <th className="pb-2 text-right font-medium">Avg fusion</th>
                    <th className="pb-2 text-right font-medium">Dominant</th>
                  </tr>
                </thead>
                <tbody className="text-white/70">
                  {topSessions.map((row) => (
                    <tr key={row.session_id} className="border-t border-white/5">
                      <td className="max-w-[10rem] truncate py-1.5 font-mono" title={row.session_id}>{row.session_id}</td>
                      <td className="py-1.5 text-right tabular-nums">{row.total_decisions}</td>
                      <td className="py-1.5 text-right tabular-nums">{pct(row.avg_toxicity_conf)}</td>
                      <td className="py-1.5 text-right tabular-nums">{pct(row.avg_fusion_score)}</td>
                      <td className="py-1.5 text-right uppercase">{row.dominant_action ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
        </>
      )}

      {/* Charts */}
      <p className="px-8 pt-5 text-xs font-medium tracking-widest text-white/50">
        LIVE FEED · EVENTS RECEIVED IN THIS BROWSER SESSION
      </p>
      {events.length === 0 ? (
        <div className="flex h-40 items-center justify-center">
          <p className="text-sm text-white/50">
            No live events yet. Start a session to see per-event charts.
          </p>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 divide-x divide-white/6 border-b border-white/6 md:grid-cols-2">
            {/* Toxicity Timeline */}
            <div className="px-8 py-6">
              <p className="mb-4 text-xs font-medium tracking-widest text-white/60">
                TOXICITY TIMELINE (LAST 50)
              </p>
              <ResponsiveContainer width="100%" height={180}>
                <LineChart data={toxicityTimeline} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                  <XAxis dataKey="i" tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <YAxis domain={[0, 100]} tickFormatter={(v: number) => `${v}`} tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <Tooltip {...tooltipStyle} formatter={(v) => [`${Number(v)}%`, 'Toxicity']} />

                  <Line isAnimationActive={!reducedMotion} type="monotone" dataKey="toxicity" stroke="#3b82f6" strokeWidth={2} dot={false} activeDot={{ r: 3, fill: '#3b82f6' }} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            {/* Emotion Distribution */}
            <div className="px-8 py-6">
              <p className="mb-4 text-xs font-medium tracking-widest text-white/60">
                EMOTION DISTRIBUTION
              </p>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={emotionDist} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                  <XAxis dataKey="emotion" tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <YAxis tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <Tooltip {...tooltipStyle} />
                  <Bar isAnimationActive={!reducedMotion} dataKey="count" radius={[2, 2, 0, 0]}>
                    {emotionDist.map((entry) => (
                      <Cell key={entry.emotion} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Flagged Categories */}
          {flaggedCategories.length > 0 && (
            <div className="px-8 py-5">
              <p className="mb-3 text-xs font-medium tracking-widest text-white/60">
                FLAGGED CATEGORIES
              </p>
              <div className="flex flex-wrap gap-2">
                {flaggedCategories.map(([label, count]) => (
                  <span
                    key={label}
                    className="flex items-center gap-1.5 rounded-md border border-white/10 bg-white/5 px-3 py-1 text-xs text-white/60"
                  >
                    <span className="capitalize">{label}</span>
                    <span className="rounded bg-white/10 px-1 py-0.5 text-white/80">
                      {count}
                    </span>
                  </span>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};

export default AnalyticsPage;
