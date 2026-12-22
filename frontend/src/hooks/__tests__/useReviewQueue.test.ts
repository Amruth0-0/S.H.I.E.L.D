import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';

vi.mock('../../services/history.service', () => ({
  listHistorySessions: vi.fn(),
  listHistoryDecisions: vi.fn(),
}));
vi.mock('../../services/analytics.service', () => ({
  listSessionReviews: vi.fn(),
  submitReview: vi.fn(),
  getFpFnRates: vi.fn(),
  getBiasReport: vi.fn(),
}));

import * as history from '../../services/history.service';
import * as analytics from '../../services/analytics.service';
import type { HistoryDecision, HistorySession } from '../../services/history.service';
import { QUEUE_DECISIONS_PER_SESSION, QUEUE_SESSION_LIMIT, reviewRequestFor, useReviewQueue, verdictOf } from '../useReviewQueue';
import { useReviewMetrics } from '../useReviewMetrics';

const h = vi.mocked(history);
const a = vi.mocked(analytics);

function decision(id: number, action: string, timestamp: number, session_id = 's1'): HistoryDecision {
  return {
    id, session_id, action, reason: '', fusion_score: 0.5, emotion: 'aggressive', emotion_confidence: 0.9,
    ser_triggered: true, transcript: `utterance ${id}`, asr_success: true, asr_fallback: false,
    toxicity_label: 'toxic', toxicity_confidence: 0.8, ser_latency_ms: 1, asr_latency_ms: 1,
    toxicity_latency_ms: 1, total_latency_ms: 3, timestamp, created_at: '2026-10-24T10:00:00',
  };
}

function session(session_id: string): HistorySession {
  return {
    session_id, user_id: 1, created_at: '2026-10-24T10:00:00', ended_at: null, bytes_received: 0,
    chunks_produced: 0, speech_chunks: 0, dropped_chunks: 0, is_active: false,
  };
}

describe('reviewRequestFor', () => {
  it('marks a correct decision without a correct_action', () => {
    expect(reviewRequestFor(decision(1, 'mute', 0), 'correct', { note: '  ok ' })).toEqual({
      decision_id: 1, is_correct: true, notes: 'ok',
    });
  });

  it('a false positive should have been allowed', () => {
    expect(reviewRequestFor(decision(2, 'mask', 0), 'false_positive')).toEqual({
      decision_id: 2, is_correct: false, correct_action: 'allow', notes: undefined,
    });
  });

  it('a false negative carries the action it should have been', () => {
    expect(reviewRequestFor(decision(3, 'allow', 0), 'false_negative', { correctAction: 'mute' })).toMatchObject({
      is_correct: false, correct_action: 'mute',
    });
  });

  it('rejects a verdict that does not fit the action', () => {
    expect(() => reviewRequestFor(decision(4, 'allow', 0), 'false_positive')).toThrow();
    expect(() => reviewRequestFor(decision(5, 'flag_for_review', 0), 'false_negative')).toThrow();
  });

  it('reads stored reviews back as verdicts', () => {
    const review = { decision_id: 1, reviewer: 'r', is_correct: false, correct_action: 'allow', notes: null, reviewed_at: null };
    expect(verdictOf(review, 'warn')).toBe('false_positive');
    expect(verdictOf({ ...review, correct_action: 'warn' }, 'allow')).toBe('false_negative');
    expect(verdictOf({ ...review, correct_action: 'warn' }, 'mask')).toBe('action_corrected');
    expect(verdictOf({ ...review, is_correct: true }, 'allow')).toBe('correct');
  });
});

describe('useReviewQueue', () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it('joins decisions with their latest review across sessions, newest first', async () => {
    h.listHistorySessions.mockResolvedValue({ success: true, total: 25, limit: 20, offset: 0, sessions: [session('s1'), session('s2')] });
    h.listHistoryDecisions.mockImplementation(async (id) => ({
      success: true, session_id: id, total: 1, limit: 200, offset: 0,
      decisions: id === 's1' ? [decision(1, 'mute', 100, 's1')] : [decision(2, 'allow', 200, 's2')],
    }));
    a.listSessionReviews.mockImplementation(async (id) => ({
      success: true, session_id: id,
      reviews: id === 's1'
        ? [{ decision_id: 1, reviewer: 'mod', is_correct: true, correct_action: null, notes: null, reviewed_at: null }]
        : [],
    }));

    const { result } = renderHook(() => useReviewQueue());
    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.hasLoaded).toBe(true);
    expect(result.current.error).toBeNull();
    expect(result.current.items.map((i) => i.decision.id)).toEqual([2, 1]);
    expect(result.current.items[1].review?.reviewer).toBe('mod');
    expect(result.current.items[0].review).toBeNull();
    expect(result.current.sessionsScanned).toBe(2);
    expect(result.current.sessionsTotal).toBe(25);
  });

  it('surfaces load errors without marking the queue loaded', async () => {
    h.listHistorySessions.mockRejectedValue(new Error('Server error (HTTP 500).'));
    const { result } = renderHook(() => useReviewQueue());
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.error).toBe('Server error (HTTP 500).');
    expect(result.current.hasLoaded).toBe(false);
  });

  it('pages beyond the original caps', async () => {
    h.listHistorySessions.mockImplementation(async ({ limit, offset }) => ({
      success: true, total: 25, limit, offset, sessions: [session(`s${offset}`)],
    }));
    h.listHistoryDecisions.mockImplementation(async (id, limit = QUEUE_DECISIONS_PER_SESSION, offset = 0) => ({
      success: true, session_id: id, total: 251, limit, offset, decisions: [decision(offset + 1, 'mask', 100, id)],
    }));
    a.listSessionReviews.mockImplementation(async (id) => ({ success: true, session_id: id, reviews: [] }));

    const { result } = renderHook(() => useReviewQueue());
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    await act(() => result.current.loadPage(4 * QUEUE_SESSION_LIMIT, 4 * QUEUE_DECISIONS_PER_SESSION));

    expect(h.listHistorySessions).toHaveBeenLastCalledWith({ limit: QUEUE_SESSION_LIMIT, offset: 20 });
    expect(h.listHistoryDecisions).toHaveBeenLastCalledWith('s20', QUEUE_DECISIONS_PER_SESSION, 200);
    expect(result.current.items[0].decision.id).toBe(201);
    expect(result.current.hasOlderDecisions).toBe(true);
  });

  it('keeps available decisions when reviews fail and restores review controls on retry', async () => {
    h.listHistorySessions.mockResolvedValue({
      success: true, total: 2, limit: QUEUE_SESSION_LIMIT, offset: 0, sessions: [session('s1'), session('s2')],
    });
    h.listHistoryDecisions.mockImplementation(async (id) => ({
      success: true, session_id: id, total: 1, limit: QUEUE_DECISIONS_PER_SESSION, offset: 0,
      decisions: id === 's1' ? [decision(1, 'mask', 100, 's1')] : [decision(2, 'mute', 50, 's2')],
    }));
    a.listSessionReviews.mockRejectedValueOnce(new Error('Reviews temporarily offline.'));
    a.listSessionReviews.mockImplementation(async (id) => ({ success: true, session_id: id, reviews: [] }));
    const { result } = renderHook(() => useReviewQueue());
    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.items.map((row) => row.decision.id)).toEqual([1, 2]);
    expect(result.current.items.map((row) => row.reviewUnavailable)).toEqual([true, false]);
    expect(result.current.error).toMatch(/1 session/);

    await act(() => result.current.refresh());
    expect(result.current.items.every((row) => row.reviewUnavailable === false)).toBe(true);
    expect(result.current.error).toBeNull();
  });

  it('submits a review and marks the row reviewed; a failure stays on the row', async () => {
    h.listHistorySessions.mockResolvedValue({ success: true, total: 1, limit: 20, offset: 0, sessions: [session('s1')] });
    h.listHistoryDecisions.mockResolvedValue({
      success: true, session_id: 's1', total: 2, limit: 200, offset: 0,
      decisions: [decision(1, 'mask', 100), decision(2, 'mute', 50)],
    });
    a.listSessionReviews.mockResolvedValue({ success: true, session_id: 's1', reviews: [] });
    a.submitReview.mockResolvedValueOnce({ success: true, review_id: 9, decision_id: 1, reviewer: 'alice', is_correct: false });
    a.submitReview.mockRejectedValueOnce(new Error('Decision 2 not found.'));

    const { result } = renderHook(() => useReviewQueue());
    await waitFor(() => expect(result.current.hasLoaded).toBe(true));

    let ok = false;
    await act(async () => {
      ok = await result.current.submit(result.current.items[0].decision, 'false_positive', { note: 'sarcasm' });
    });
    expect(ok).toBe(true);
    expect(a.submitReview).toHaveBeenCalledWith({ decision_id: 1, is_correct: false, correct_action: 'allow', notes: 'sarcasm' });
    expect(result.current.items[0].review).toMatchObject({ reviewer: 'alice', is_correct: false, correct_action: 'allow', notes: 'sarcasm' });
    expect(result.current.pending.size).toBe(0);

    await act(async () => {
      ok = await result.current.submit(result.current.items[1].decision, 'correct');
    });
    expect(ok).toBe(false);
    expect(result.current.rowErrors[2]).toBe('Decision 2 not found.');
    expect(result.current.items[1].review).toBeNull();
  });
});

describe('useReviewMetrics', () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it('requests nothing when disabled (role without access)', async () => {
    const { result } = renderHook(() => useReviewMetrics(false));
    await act(async () => {});
    expect(a.getFpFnRates).not.toHaveBeenCalled();
    expect(a.getBiasReport).not.toHaveBeenCalled();
    expect(result.current.isLoading).toBe(false);
  });

  it('loads rates and the bias report when enabled', async () => {
    a.getFpFnRates.mockResolvedValue({
      success: true,
      rates: { reviewed_count: 4, tp: 2, tn: 1, fp: 1, fn: 0, fpr: 0.5, fnr: 0, precision: 0.67, recall: 1, f1: 0.8, fpr_ci_95: [0.09, 0.91], fnr_ci_95: [0, 0.66] },
    });
    a.getBiasReport.mockResolvedValue({
      success: true, total_evaluated: 0, aave_count: 0, sae_count: 0, uncertain_count: 0,
      aave_flagging_rate: null, sae_flagging_rate: null, flagging_rate_gap: null, flagging_chi2_pvalue: null,
      aave_fpr: null, sae_fpr: null, fpr_gap: null, is_conclusive: false,
      inconclusiveness_reasons: ['Too few samples'], proxy_limitations: [], summary_text: '',
    });
    const { result } = renderHook(() => useReviewMetrics(true));
    await waitFor(() => expect(result.current.hasLoaded).toBe(true));
    expect(result.current.rates?.fp).toBe(1);
    expect(result.current.bias?.is_conclusive).toBe(false);
    expect(result.current.error).toBeNull();
  });
});
