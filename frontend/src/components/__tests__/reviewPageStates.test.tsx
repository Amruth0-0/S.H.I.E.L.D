import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';

vi.mock('../../hooks/useReviewQueue', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../hooks/useReviewQueue')>();
  return { ...actual, useReviewQueue: vi.fn() };
});
vi.mock('../../hooks/useReviewMetrics', () => ({ useReviewMetrics: vi.fn() }));
vi.mock('../../context/DemoContext', () => ({ useDemoContext: () => ({ isDemoMode: false }) }));
vi.mock('../../context/AuthContext', () => ({ useAuth: vi.fn() }));

import { useReviewQueue, type ReviewItem } from '../../hooks/useReviewQueue';
import { useReviewMetrics } from '../../hooks/useReviewMetrics';
import { useAuth } from '../../context/AuthContext';
import type { HistoryDecision } from '../../services/history.service';
import ReviewPage from '../../pages/ReviewPage';

function decision(id: number, action: string, overrides: Partial<HistoryDecision> = {}): HistoryDecision {
  return {
    id, session_id: 'session-abcdef', action, reason: 'toxic speech', fusion_score: 0.7, emotion: 'aggressive',
    emotion_confidence: 0.9, ser_triggered: true, transcript: `utterance ${id}`, asr_success: true,
    asr_fallback: false, toxicity_label: 'toxic', toxicity_confidence: 0.85, ser_latency_ms: 1,
    asr_latency_ms: 1, toxicity_latency_ms: 1, total_latency_ms: 3, timestamp: 1_760_000_000 + id,
    created_at: '2026-10-24T10:00:00', ...overrides,
  };
}

type Queue = ReturnType<typeof useReviewQueue>;

function queue(overrides: Partial<Queue> = {}): Queue {
  return {
    items: [], sessionsScanned: 1, sessionsTotal: 1, isLoading: false, hasLoaded: true, error: null,
    sessionOffset: 0, decisionOffset: 0, hasOlderDecisions: false,
    pending: new Set(), rowErrors: {}, loadPage: vi.fn(async () => {}),
    refresh: vi.fn(async () => {}), submit: vi.fn(async () => true),
    ...overrides,
  };
}

function signIn(role: string) {
  vi.mocked(useAuth).mockReturnValue({
    status: 'authenticated', user: { id: 1, username: 'alice', role, is_active: true }, notice: null,
    login: vi.fn(), register: vi.fn(), logout: vi.fn(),
  });
}

function renderPage() {
  return render(
    <MemoryRouter>
      <ReviewPage />
    </MemoryRouter>,
  );
}

beforeEach(() => {
  vi.mocked(useReviewMetrics).mockReturnValue({
    rates: null, bias: null, isLoading: true, hasLoaded: false, error: null, refresh: vi.fn(async () => {}),
  });
  signIn('user');
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe('ReviewPage states', () => {
  it('can page the sessions and decisions independently', () => {
    const q = queue({ sessionsTotal: 30, hasOlderDecisions: true });
    vi.mocked(useReviewQueue).mockReturnValue(q);
    renderPage();
    fireEvent.click(screen.getByRole('button', { name: 'Older sessions' }));
    fireEvent.click(screen.getByRole('button', { name: 'Older decisions' }));
    expect(q.loadPage).toHaveBeenNthCalledWith(1, 5, 0);
    expect(q.loadPage).toHaveBeenNthCalledWith(2, 0, 50);
  });

  it('shows a loading state before the first response', () => {
    vi.mocked(useReviewQueue).mockReturnValue(queue({ isLoading: true, hasLoaded: false }));
    renderPage();
    expect(screen.getByText('Loading review queue…')).toBeTruthy();
  });

  it('shows the error, not the empty state, when the first load failed', () => {
    vi.mocked(useReviewQueue).mockReturnValue(queue({ hasLoaded: false, error: 'Server error (HTTP 500).' }));
    renderPage();
    expect(screen.getByRole('alert').textContent).toContain('HTTP 500');
    expect(screen.getByText(/review queue is unavailable/)).toBeTruthy();
    expect(screen.queryByText(/No saved decisions yet/)).toBeNull();
  });

  it('shows the empty state when there are no saved decisions', () => {
    vi.mocked(useReviewQueue).mockReturnValue(queue());
    renderPage();
    expect(screen.getByText(/No saved decisions yet/)).toBeTruthy();
  });

  it('lists flagged decisions first; allowed ones appear under All unreviewed', () => {
    const items: ReviewItem[] = [
      { decision: decision(1, 'mute'), review: null },
      { decision: decision(2, 'allow', { transcript: 'quiet one', toxicity_label: 'safe', toxicity_confidence: 0.9 }), review: null },
    ];
    vi.mocked(useReviewQueue).mockReturnValue(queue({ items }));
    renderPage();

    expect(screen.getByText('utterance 1')).toBeTruthy();
    expect(screen.queryByText('quiet one')).toBeNull();
    expect(screen.getByText('Aggressive')).toBeTruthy();
    expect(screen.getByText('85%')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'False positive' })).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: /All unreviewed/ }));
    expect(screen.getByText('quiet one')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'False negative' })).toBeTruthy();
  });

  it('submits a verdict with the note', () => {
    const q = queue({ items: [{ decision: decision(1, 'mask'), review: null }] });
    vi.mocked(useReviewQueue).mockReturnValue(q);
    renderPage();

    fireEvent.change(screen.getByLabelText(/Note for decision 1/), { target: { value: 'sarcasm' } });
    fireEvent.click(screen.getByRole('button', { name: 'False positive' }));
    expect(q.submit).toHaveBeenCalledWith(q.items[0].decision, 'false_positive', expect.objectContaining({ note: 'sarcasm' }));
  });

  it('shows a row error and a reviewed verdict', () => {
    vi.mocked(useReviewQueue).mockReturnValue(
      queue({
        items: [
          { decision: decision(1, 'mute'), review: null },
          {
            decision: decision(2, 'flag_for_review'),
            review: { decision_id: 2, reviewer: 'mod', is_correct: false, correct_action: 'allow', notes: 'fine', reviewed_at: null },
          },
        ],
        rowErrors: { 1: 'Decision 1 not found.' },
      }),
    );
    renderPage();
    expect(screen.getByRole('alert').textContent).toBe('Decision 1 not found.');

    fireEvent.click(screen.getByRole('button', { name: /^Reviewed/ }));
    expect(screen.getByText(/False positive → allow/)).toBeTruthy();
    expect(screen.getByText('by mod')).toBeTruthy();
  });

  it('hides the metrics section from users and does not request it', () => {
    vi.mocked(useReviewQueue).mockReturnValue(queue());
    renderPage();
    expect(screen.queryByText(/QUALITY METRICS/)).toBeNull();
    expect(useReviewMetrics).not.toHaveBeenCalled();
  });

  it('shows FP/FN rates and the bias report to moderators', () => {
    signIn('moderator');
    vi.mocked(useReviewQueue).mockReturnValue(queue());
    vi.mocked(useReviewMetrics).mockReturnValue({
      rates: { reviewed_count: 4, tp: 2, tn: 1, fp: 1, fn: 0, fpr: 0.5, fnr: 0, precision: 0.67, recall: 1, f1: 0.8, fpr_ci_95: [0.09, 0.91], fnr_ci_95: null },
      bias: {
        success: true, total_evaluated: 10, aave_count: 3, sae_count: 5, uncertain_count: 2,
        aave_flagging_rate: 0.33, sae_flagging_rate: 0.2, flagging_rate_gap: 0.13, flagging_chi2_pvalue: 0.6,
        aave_fpr: null, sae_fpr: null, fpr_gap: null, is_conclusive: false,
        inconclusiveness_reasons: ['Too few AAVE samples.'], proxy_limitations: ['Lexical proxy only.'], summary_text: '',
      },
      isLoading: false, hasLoaded: true, error: null, refresh: vi.fn(async () => {}),
    });
    renderPage();
    expect(screen.getByText(/QUALITY METRICS/)).toBeTruthy();
    expect(screen.getByText('50%')).toBeTruthy();
    expect(screen.getByText('95% CI 9%–91%')).toBeTruthy();
    expect(screen.getByText('Inconclusive')).toBeTruthy();
    expect(screen.getByText('Too few AAVE samples.')).toBeTruthy();
    expect(screen.getByText(/only their own sessions are listed/)).toBeTruthy();
  });
});
