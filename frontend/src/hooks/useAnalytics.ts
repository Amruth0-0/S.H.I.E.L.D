import { useCallback, useEffect, useRef, useState } from 'react';
import {
  getActionTotals,
  getDailyTrends,
  getSessionSummary,
  type ActionTotalRow,
  type DailyTrendRow,
  type SessionSummaryRow,
} from '../services/analytics.service';

/** Decision counts per action; `flag` counts backend `flag_for_review` (and legacy `flag`). */
export interface ActionCounts {
  total: number;
  allow: number;
  warn: number;
  mask: number;
  mute: number;
  flag: number;
}

export interface DailyActionPoint extends Omit<ActionCounts, 'total'> {
  date: string;
}

const EMPTY_COUNTS: ActionCounts = { total: 0, allow: 0, warn: 0, mask: 0, mute: 0, flag: 0 };

function actionKey(action: string): keyof Omit<ActionCounts, 'total'> | null {
  switch (action) {
    case 'allow':
    case 'warn':
    case 'mask':
    case 'mute':
      return action;
    case 'flag':
    case 'flag_for_review':
      return 'flag';
    default:
      return null;
  }
}

/** Collapse /analytics/trends/totals rows into per-action counts. */
export function summariseTotals(rows: ActionTotalRow[]): ActionCounts {
  return rows.reduce<ActionCounts>(
    (acc, row) => {
      const key = actionKey(row.action);
      acc.total += row.count;
      if (key) acc[key] += row.count;
      return acc;
    },
    { ...EMPTY_COUNTS },
  );
}

/** Pivot /analytics/trends/daily rows (date, action, count) into one point per date. */
export function pivotDaily(rows: DailyTrendRow[]): DailyActionPoint[] {
  const byDate = new Map<string, DailyActionPoint>();
  for (const row of rows) {
    const key = actionKey(row.action);
    if (!key) continue;
    const point = byDate.get(row.date) ?? { date: row.date, allow: 0, warn: 0, mask: 0, mute: 0, flag: 0 };
    point[key] += row.count;
    byDate.set(row.date, point);
  }
  return [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date));
}

interface AnalyticsState {
  totals: ActionCounts;
  daily: DailyActionPoint[];
  sessions: SessionSummaryRow[];
  isLoading: boolean;
  /** True once one load succeeded; later failures keep the old data. */
  hasLoaded: boolean;
  error: string | null;
  lastUpdated: Date | null;
}

/**
 * useAnalytics
 *
 * Loads persisted moderation analytics from the backend /analytics/* endpoints
 * (action totals, daily trend, per-session summary) and refreshes them every
 * `refreshMs` milliseconds (0 disables polling). Data is scoped to the
 * signed-in user's sessions by the backend.
 */
export function useAnalytics(refreshMs = 30_000) {
  const [state, setState] = useState<AnalyticsState>({
    totals: EMPTY_COUNTS,
    daily: [],
    sessions: [],
    isLoading: true,
    hasLoaded: false,
    error: null,
    lastUpdated: null,
  });
  const mounted = useRef(true);

  const refresh = useCallback(async () => {
    setState((prev) => ({ ...prev, isLoading: true }));
    try {
      const [totals, daily, sessions] = await Promise.all([
        getActionTotals(),
        getDailyTrends(),
        getSessionSummary(),
      ]);
      if (!mounted.current) return;
      setState({
        totals: summariseTotals(totals.totals),
        daily: pivotDaily(daily.rows),
        sessions: sessions.rows,
        isLoading: false,
        hasLoaded: true,
        error: null,
        lastUpdated: new Date(),
      });
    } catch (err) {
      if (!mounted.current) return;
      setState((prev) => ({
        ...prev,
        isLoading: false,
        error: err instanceof Error ? err.message : 'Failed to load analytics.',
      }));
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    void refresh();
    if (refreshMs <= 0) {
      return () => {
        mounted.current = false;
      };
    }
    const timer = setInterval(() => void refresh(), refreshMs);
    return () => {
      mounted.current = false;
      clearInterval(timer);
    };
  }, [refresh, refreshMs]);

  return { ...state, refresh };
}
