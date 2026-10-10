import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';

vi.mock('../../services/analytics.service', () => ({
  getActionTotals: vi.fn(),
  getDailyTrends: vi.fn(),
  getSessionSummary: vi.fn(),
}));

import * as analytics from '../../services/analytics.service';
import { pivotDaily, summariseTotals, useAnalytics } from '../useAnalytics';

const mocked = vi.mocked(analytics);

describe('summariseTotals', () => {
  it('maps backend actions, folding flag_for_review into flag', () => {
    const counts = summariseTotals([
      { action: 'allow', count: 5, pct: 50 },
      { action: 'mute', count: 3, pct: 30 },
      { action: 'flag_for_review', count: 2, pct: 20 },
    ]);
    expect(counts).toEqual({ total: 10, allow: 5, warn: 0, mask: 0, mute: 3, flag: 2 });
  });
});

describe('pivotDaily', () => {
  it('pivots (date, action, count) rows into sorted per-date points', () => {
    const points = pivotDaily([
      { date: '2026-10-02', action: 'mask', count: 1 },
      { date: '2026-10-01', action: 'warn', count: 4 },
      { date: '2026-10-02', action: 'flag_for_review', count: 2 },
    ]);
    expect(points).toEqual([
      { date: '2026-10-01', allow: 0, warn: 4, mask: 0, mute: 0, flag: 0 },
      { date: '2026-10-02', allow: 0, warn: 0, mask: 1, mute: 0, flag: 2 },
    ]);
  });
});

describe('useAnalytics', () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it('loads totals, daily trend and session summary from the API', async () => {
    mocked.getActionTotals.mockResolvedValue({ success: true, totals: [{ action: 'mute', count: 2, pct: 100 }] });
    mocked.getDailyTrends.mockResolvedValue({
      success: true, since: null, until: null, rows: [{ date: '2026-10-08', action: 'mute', count: 2 }],
    });
    mocked.getSessionSummary.mockResolvedValue({
      success: true,
      total_sessions: 1,
      rows: [{
        session_id: 's1', user_id: 1, created_at: null, ended_at: null, is_active: false,
        total_decisions: 2, avg_emotion_conf: 0.9, avg_toxicity_conf: 0.8, avg_fusion_score: 0.84,
        dominant_action: 'mute',
      }],
    });

    const { result } = renderHook(() => useAnalytics(0));
    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.error).toBeNull();
    expect(result.current.totals.mute).toBe(2);
    expect(result.current.daily).toEqual([{ date: '2026-10-08', allow: 0, warn: 0, mask: 0, mute: 2, flag: 0 }]);
    expect(result.current.sessions.map((s) => s.session_id)).toEqual(['s1']);
    expect(result.current.lastUpdated).not.toBeNull();
    expect(result.current.hasLoaded).toBe(true);
  });

  it('surfaces API errors', async () => {
    mocked.getActionTotals.mockRejectedValue(new Error('Session expired. Please sign in again.'));
    mocked.getDailyTrends.mockResolvedValue({ success: true, since: null, until: null, rows: [] });
    mocked.getSessionSummary.mockResolvedValue({ success: true, total_sessions: 0, rows: [] });

    const { result } = renderHook(() => useAnalytics(0));
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.error).toBe('Session expired. Please sign in again.');
    expect(result.current.totals.total).toBe(0);
    // Never loaded: the page must show "unavailable", not "no decisions yet".
    expect(result.current.hasLoaded).toBe(false);
  });
});
