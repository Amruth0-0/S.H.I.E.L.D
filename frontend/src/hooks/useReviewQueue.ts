import { useCallback, useEffect, useRef, useState } from 'react';
import { listHistoryDecisions, listHistorySessions, type HistoryDecision } from '../services/history.service';
import {
  listSessionReviews,
  submitReview,
  type DecisionReview,
  type ReviewRequest,
} from '../services/analytics.service';

/** Page sizes bound the number of requests and decisions per view. */
export const QUEUE_SESSION_LIMIT = 5;
export const QUEUE_DECISIONS_PER_SESSION = 50;

/** Actions that act on speech; the "Needs review" filter shows these. */
const QUEUE_ACTIONS = new Set(['mask', 'mute', 'flag', 'flag_for_review']);

/** Actions that count as flagging when comparing the decision and its review. */
const FLAGGING_ACTIONS = new Set(['warn', 'mask', 'mute', 'flag', 'flag_for_review']);

export type Verdict = 'correct' | 'false_positive' | 'false_negative';

export interface ReviewItem {
  decision: HistoryDecision;
  /** Latest review, or null while unreviewed. */
  review: DecisionReview | null;
  reviewUnavailable?: boolean;
}

export function needsReview(action: string): boolean {
  return QUEUE_ACTIONS.has(action);
}

export function isFlaggingAction(action: string): boolean {
  return FLAGGING_ACTIONS.has(action);
}

/** The error a reviewer can report for this action: FP for flagging actions, FN for `allow`. */
export function errorVerdictFor(action: string): Exclude<Verdict, 'correct'> {
  return isFlaggingAction(action) ? 'false_positive' : 'false_negative';
}

/** How a stored review reads for this action. */
export function verdictOf(review: DecisionReview, action: string): Verdict | 'action_corrected' {
  if (review.is_correct) return 'correct';
  if (review.correct_action && isFlaggingAction(action) === isFlaggingAction(review.correct_action)) {
    return 'action_corrected';
  }
  return errorVerdictFor(action);
}

/**
 * Build the POST body for a verdict. A false positive should have been
 * `allow`; a false negative needs the action it should have been (`correctAction`).
 */
export function reviewRequestFor(
  decision: HistoryDecision,
  verdict: Verdict,
  opts: { note?: string; correctAction?: string } = {},
): ReviewRequest {
  const notes = opts.note?.trim() || undefined;
  if (verdict === 'correct') return { decision_id: decision.id, is_correct: true, notes };
  if (verdict !== errorVerdictFor(decision.action)) {
    throw new Error(`A '${decision.action}' decision cannot be a ${verdict.replace('_', ' ')}.`);
  }
  const correct_action = verdict === 'false_positive' ? 'allow' : opts.correctAction ?? 'mask';
  return { decision_id: decision.id, is_correct: false, correct_action, notes };
}

interface QueueState {
  items: ReviewItem[];
  sessionsScanned: number;
  sessionsTotal: number;
  sessionOffset: number;
  decisionOffset: number;
  hasOlderDecisions: boolean;
  isLoading: boolean;
  /** True once one load succeeded; later failures keep the old items. */
  hasLoaded: boolean;
  error: string | null;
  /** Decision ids with a review request in flight. */
  pending: ReadonlySet<number>;
  /** Per-decision submit errors. */
  rowErrors: Readonly<Record<number, string>>;
}

function message(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

/**
 * useReviewQueue
 *
 * Builds a page of the human-review queue from the caller's sessions
 * (admins: everyone's, as /history allows) — each session's decisions plus
 * their latest review — and submits reviews to POST /analytics/fp-fn/reviews.
 */
export function useReviewQueue() {
  const [state, setState] = useState<QueueState>({
    items: [],
    sessionsScanned: 0,
    sessionsTotal: 0,
    sessionOffset: 0,
    decisionOffset: 0,
    hasOlderDecisions: false,
    isLoading: true,
    hasLoaded: false,
    error: null,
    pending: new Set(),
    rowErrors: {},
  });
  const mounted = useRef(true);
  const requestId = useRef(0);

  const loadPage = useCallback(async (sessionOffset: number, decisionOffset: number) => {
    const request = ++requestId.current;
    setState((prev) => ({ ...prev, isLoading: true }));
    try {
      const page = await listHistorySessions({ limit: QUEUE_SESSION_LIMIT, offset: sessionOffset });
      const perSession = await Promise.all(
        page.sessions.map(async (s) => {
          const [decisions, reviews] = await Promise.allSettled([
            listHistoryDecisions(s.session_id, QUEUE_DECISIONS_PER_SESSION, decisionOffset),
            listSessionReviews(s.session_id),
          ]);
          const byDecision = new Map(
            reviews.status === 'fulfilled' ? reviews.value.reviews.map((r) => [r.decision_id, r]) : [],
          );
          return { id: s.session_id, decisions, reviews, byDecision };
        }),
      );
      if (request !== requestId.current) return;
      setState((prev) => {
        const samePage = prev.sessionOffset === sessionOffset && prev.decisionOffset === decisionOffset;
        const failed = perSession.filter(({ decisions, reviews }) => (
          decisions.status === 'rejected' || reviews.status === 'rejected'
        ));
        const items = perSession.flatMap(({ id, decisions, reviews, byDecision }) => {
          const reviewUnavailable = reviews.status === 'rejected';
          if (decisions.status === 'rejected') {
            return samePage
              ? prev.items.filter((item) => item.decision.session_id === id)
                  .map((item) => ({ ...item, reviewUnavailable: true }))
              : [];
          }
          return decisions.value.decisions.map((decision) => ({
            decision,
            review: byDecision.get(decision.id) ?? null,
            reviewUnavailable,
          }));
        });
        return {
          ...prev,
          items: items.sort((a, b) => b.decision.timestamp - a.decision.timestamp),
          sessionsScanned: page.sessions.length,
          sessionsTotal: page.total,
          sessionOffset,
          decisionOffset,
          hasOlderDecisions: perSession.some(({ decisions }) => decisions.status === 'fulfilled'
            ? decisions.value.total > decisionOffset + QUEUE_DECISIONS_PER_SESSION
            : samePage && prev.hasOlderDecisions),
          isLoading: false,
          hasLoaded: true,
          error: failed.length
            ? `Some decisions or reviews could not be loaded for ${failed.length} session(s). Use Refresh to retry.`
            : null,
          rowErrors: {},
        };
      });
    } catch (err) {
      if (request !== requestId.current) return;
      setState((prev) => ({ ...prev, isLoading: false, error: message(err, 'Failed to load the review queue.') }));
    }
  }, []);

  const refresh = () => loadPage(state.sessionOffset, state.decisionOffset);

  /** Submit a verdict; resolves true once the backend has stored it. */
  const submit = useCallback(
    async (decision: HistoryDecision, verdict: Verdict, opts: { note?: string; correctAction?: string } = {}) => {
      const id = decision.id;
      setState((prev) => {
        const rowErrors = { ...prev.rowErrors };
        delete rowErrors[id];
        return { ...prev, pending: new Set(prev.pending).add(id), rowErrors };
      });
      const done = (update: (prev: QueueState) => Partial<QueueState>) =>
        setState((prev) => {
          const pending = new Set(prev.pending);
          pending.delete(id);
          return { ...prev, pending, ...update(prev) };
        });
      try {
        const body = reviewRequestFor(decision, verdict, opts);
        const res = await submitReview(body);
        if (!mounted.current) return true;
        const review: DecisionReview = {
          decision_id: id,
          reviewer: res.reviewer,
          is_correct: res.is_correct,
          correct_action: body.correct_action ?? null,
          notes: body.notes ?? null,
          reviewed_at: new Date().toISOString(),
        };
        done((prev) => ({
          items: prev.items.map((item) => (item.decision.id === id ? { ...item, review } : item)),
        }));
        return true;
      } catch (err) {
        if (mounted.current) {
          done((prev) => ({ rowErrors: { ...prev.rowErrors, [id]: message(err, 'Failed to save review.') } }));
        }
        return false;
      }
    },
    [],
  );

  useEffect(() => {
    mounted.current = true;
    void loadPage(0, 0);
    return () => {
      mounted.current = false;
      requestId.current += 1;
    };
  }, [loadPage]);

  return { ...state, loadPage, refresh, submit };
}
