/**
 * analytics.service.ts
 * ────────────────────
 * Typed wrappers for the analytics REST API (backend/controllers/analytics.py).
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

/**
 * One row of GET /analytics/sessions/summary after `normaliseSummaryRow`.
 * The backend serialises a pandas frame: sessions without decisions have
 * `total_decisions: null`, `is_active` is 0/1 and a missing `ended_at` is "NaT".
 */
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

function finiteOrNull(value: unknown): number | null {
  const n = typeof value === 'number' ? value : value == null ? NaN : Number(value);
  return Number.isFinite(n) ? n : null;
}

function isoOrNull(value: unknown): string | null {
  return typeof value === 'string' && value && value !== 'NaT' ? value : null;
}

/** Coerce a raw summary row (see SessionSummaryRow) into its declared types. */
export function normaliseSummaryRow(raw: Record<string, unknown>): SessionSummaryRow {
  return {
    session_id: String(raw.session_id ?? ''),
    user_id: finiteOrNull(raw.user_id),
    created_at: isoOrNull(raw.created_at),
    ended_at: isoOrNull(raw.ended_at),
    is_active: Boolean(Number(raw.is_active ?? 0)),
    total_decisions: finiteOrNull(raw.total_decisions) ?? 0,
    avg_emotion_conf: finiteOrNull(raw.avg_emotion_conf),
    avg_toxicity_conf: finiteOrNull(raw.avg_toxicity_conf),
    avg_fusion_score: finiteOrNull(raw.avg_fusion_score),
    dominant_action: typeof raw.dominant_action === 'string' ? raw.dominant_action : null,
  };
}

export async function getSessionSummary(): Promise<SessionSummaryResult> {
  const raw = await apiJson<{ success: boolean; total_sessions: number; rows?: Record<string, unknown>[] }>(
    '/analytics/sessions/summary',
  );
  const rows = (raw.rows ?? []).map(normaliseSummaryRow);
  return { success: raw.success, total_sessions: raw.total_sessions ?? rows.length, rows };
}
