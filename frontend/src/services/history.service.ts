/**
 * history.service.ts
 * ──────────────────
 * Typed wrappers for the history REST API.
 *
 * Backend contract (confirmed from controllers/history.py):
 *   GET    /history/sessions                           → PaginatedSessionsResponse
 *   GET    /history/sessions/{id}                      → SessionDetailResponse
 *   GET    /history/sessions/{id}/decisions            → PaginatedDecisionsResponse
 *   DELETE /history/sessions/{id}                      → DeleteResponse
 */

import { apiJson, apiFetch } from './http';

// ── Types ─────────────────────────────────────────────────────────────────────

export interface HistorySession {
  session_id: string;
  user_id: number | null;
  created_at: string;
  ended_at: string | null;
  bytes_received: number;
  chunks_produced: number;
  speech_chunks: number;
  dropped_chunks: number;
  is_active: boolean;
}

export interface HistoryDecision {
  id: number;
  session_id: string;
  action: string;
  reason: string;
  fusion_score: number;
  emotion: string;
  emotion_confidence: number;
  ser_triggered: boolean;
  transcript: string;
  asr_success: boolean;
  asr_fallback: boolean;
  toxicity_label: string;
  toxicity_confidence: number;
  ser_latency_ms: number;
  asr_latency_ms: number;
  toxicity_latency_ms: number;
  total_latency_ms: number;
  timestamp: number;
  created_at: string;
}

export interface PaginatedSessions {
  success: boolean;
  total: number;
  limit: number;
  offset: number;
  sessions: HistorySession[];
}

export interface PaginatedDecisions {
  success: boolean;
  session_id: string;
  total: number;
  limit: number;
  offset: number;
  decisions: HistoryDecision[];
}

export interface SessionDetailResult {
  success: boolean;
  session: HistorySession;
}

export interface DeleteResult {
  success: boolean;
  message: string;
}

// ── Query helpers ─────────────────────────────────────────────────────────────

export interface SessionListQuery {
  user_id?: number;
  limit: number;
  offset: number;
}

// ── API functions ─────────────────────────────────────────────────────────────

export function listHistorySessions(q: SessionListQuery): Promise<PaginatedSessions> {
  const p = new URLSearchParams();
  if (q.user_id !== undefined) p.set('user_id', String(q.user_id));
  p.set('limit', String(q.limit));
  p.set('offset', String(q.offset));
  return apiJson<PaginatedSessions>(`/history/sessions?${p.toString()}`);
}

export function getHistorySession(sessionId: string): Promise<SessionDetailResult> {
  return apiJson<SessionDetailResult>(`/history/sessions/${encodeURIComponent(sessionId)}`);
}

export function listHistoryDecisions(
  sessionId: string,
  limit = 50,
  offset = 0,
): Promise<PaginatedDecisions> {
  return apiJson<PaginatedDecisions>(
    `/history/sessions/${encodeURIComponent(sessionId)}/decisions?limit=${limit}&offset=${offset}`,
  );
}

export async function deleteHistorySession(sessionId: string): Promise<DeleteResult> {
  const res = await apiFetch(`/history/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
  });
  return res.json() as Promise<DeleteResult>;
}
