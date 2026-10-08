/**
 * analytics.service.ts
 * ────────────────────
 * Typed wrappers for the analytics REST API (backend/analytics/routes.py).
 * Results are scoped to the caller's own sessions (admins: everything).
 *
 *   GET /analytics/trends/totals     → ActionTotalsResult
 *   GET /analytics/trends/daily      → TrendResult
 *   GET /analytics/sessions/summary  → SessionSummaryResult
 */

import { apiJson } from './http';

// ── Types ─────────────────────────────────────────────────────────────────────

/** Backend action names as stored in the decisions table. */
export type DecisionAction = 'allow' | 'warn' | 'mask' | 'mute' | 'flag_for_review';

export interface ActionTotalRow {
  action: DecisionAction | string;
  count: number;
  pct: number;
}

export interface ActionTotalsResult {
  success: boolean;
  totals: ActionTotalRow[];
}

export interface DailyTrendRow {
  date: string;   // YYYY-MM-DD
  action: DecisionAction | string;
  count: number;
}

export interface TrendResult {
  success: boolean;
  since: string | null;
  until: string | null;
  rows: DailyTrendRow[];
}

export interface SessionSummaryRow {
  session_id: string;
  user_id: number | null;
  created_at: string | null;
  ended_at: string | null;
  is_active: boolean;
  total_decisions: number;
  avg_emotion_conf: number | null;
  avg_toxicity_conf: number | null;
  avg_fusion_score: number | null;
  dominant_action: string | null;
}

export interface SessionSummaryResult {
  success: boolean;
  total_sessions: number;
  rows: SessionSummaryRow[];
}

export interface DateRange {
  since?: string;
  until?: string;
}

// ── API functions ─────────────────────────────────────────────────────────────

function rangeQuery(range: DateRange): string {
  const p = new URLSearchParams();
  if (range.since) p.set('since', range.since);
  if (range.until) p.set('until', range.until);
  const q = p.toString();
  return q ? `?${q}` : '';
}

export function getActionTotals(range: DateRange = {}): Promise<ActionTotalsResult> {
  return apiJson<ActionTotalsResult>(`/analytics/trends/totals${rangeQuery(range)}`);
}

export function getDailyTrends(range: DateRange = {}): Promise<TrendResult> {
  return apiJson<TrendResult>(`/analytics/trends/daily${rangeQuery(range)}`);
}

export function getSessionSummary(): Promise<SessionSummaryResult> {
  return apiJson<SessionSummaryResult>('/analytics/sessions/summary');
}
