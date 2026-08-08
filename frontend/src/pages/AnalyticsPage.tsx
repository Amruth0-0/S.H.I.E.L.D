import React, { useMemo } from 'react';
import {
  LineChart, Line,
  BarChart, Bar,
  XAxis, YAxis,
  CartesianGrid, Tooltip,
  Cell,
  ResponsiveContainer,
} from 'recharts';

import { useModerationContext } from '../context/ModerationContext';
import { useSessionContext } from '../context/SessionContext';
import type { Emotion } from '../types';
import { EMOTION_COLORS } from '../utils/formatters';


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
      <p className="text-xs font-medium tracking-widest text-white/30">{label}</p>
      <p className={`mt-1 text-3xl font-black tabular-nums ${valueColor}`}>{value}</p>
    </div>
  );
}

const AnalyticsPage: React.FC = () => {
  const { events, stats } = useModerationContext();
  const { sessions } = useSessionContext();

  // Toxicity timeline — last 50 events
  const toxicityTimeline = useMemo(
    () =>
      [...events]
        .slice(0, 50)
        .reverse()
        .map((e, i) => ({
          i: i + 1,
          toxicity: Math.round(e.toxicity.confidence * 100),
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
      {/* Header */}
      <div className="border-b border-white/6 px-8 py-5">
        <h1 className="text-2xl font-black text-white">Analytics</h1>
        <p className="mt-0.5 text-xs font-medium tracking-widest text-white/30">
          AGGREGATE MODERATION METRICS · AUTO-REFRESH 5S
        </p>
      </div>

      {/* Stat Row */}
      <div className="grid grid-cols-3 divide-x divide-white/6 border-b border-white/6 md:grid-cols-6">
        <StatCell label="SESSIONS" value={sessions.length} />
        <StatCell label="UTTERANCES" value={stats.total} />
        <StatCell label="ALLOWED" value={stats.safe} valueColor="text-emerald-400" />
        <StatCell label="WARNED" value={stats.warned} valueColor={stats.warned > 0 ? 'text-amber-400' : 'text-white'} />
        <StatCell label="MUTED" value={stats.muted} valueColor={stats.muted > 0 ? 'text-orange-400' : 'text-white'} />
        <StatCell label="BLOCKED" value={stats.flagged} valueColor={stats.flagged > 0 ? 'text-red-400' : 'text-white'} />
      </div>

      {/* Charts */}
      {events.length === 0 ? (
        <div className="flex h-64 items-center justify-center">
          <p className="text-sm text-white/25">
            No data yet. Start a session to collect analytics.
          </p>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 divide-x divide-white/6 border-b border-white/6 md:grid-cols-2">
            {/* Toxicity Timeline */}
            <div className="px-8 py-6">
              <p className="mb-4 text-xs font-medium tracking-widest text-white/40">
                TOXICITY TIMELINE (LAST 50)
              </p>
              <ResponsiveContainer width="100%" height={180}>
                <LineChart data={toxicityTimeline} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                  <XAxis dataKey="i" tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <YAxis domain={[0, 100]} tickFormatter={(v: number) => `${v}`} tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <Tooltip {...tooltipStyle} formatter={(v) => [`${Number(v)}%`, 'Toxicity']} />

                  <Line type="monotone" dataKey="toxicity" stroke="#3b82f6" strokeWidth={2} dot={false} activeDot={{ r: 3, fill: '#3b82f6' }} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            {/* Emotion Distribution */}
            <div className="px-8 py-6">
              <p className="mb-4 text-xs font-medium tracking-widest text-white/40">
                EMOTION DISTRIBUTION
              </p>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={emotionDist} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                  <XAxis dataKey="emotion" tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <YAxis tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
                  <Tooltip {...tooltipStyle} />
                  <Bar dataKey="count" radius={[2, 2, 0, 0]}>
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
              <p className="mb-3 text-xs font-medium tracking-widest text-white/40">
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
