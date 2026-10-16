import { describe, it, expect, vi, afterEach } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';

vi.mock('../../hooks/useAnalytics', () => ({ useAnalytics: vi.fn() }));
vi.mock('../../context/DemoContext', () => ({ useDemoContext: () => ({ isDemoMode: false }) }));
vi.mock('../../context/ModerationContext', () => ({
  useModerationContext: () => ({ events: [] }),
}));

import { useAnalytics } from '../../hooks/useAnalytics';
import AnalyticsPage from '../../pages/AnalyticsPage';

const EMPTY = { total: 0, allow: 0, warn: 0, mask: 0, mute: 0, flag: 0 };

function state(
  overrides: Partial<ReturnType<typeof useAnalytics>>,
): ReturnType<typeof useAnalytics> {
  return {
    totals: EMPTY,
    daily: [],
    sessions: [],
    isLoading: false,
    hasLoaded: true,
    error: null,
    lastUpdated: new Date('2026-10-10T12:00:00Z'),
    refresh: vi.fn(async () => {}),
    ...overrides,
  };
}

afterEach(cleanup);

describe('AnalyticsPage states', () => {
  it('shows a loading state before the first response', () => {
    vi.mocked(useAnalytics).mockReturnValue(
      state({ isLoading: true, hasLoaded: false, lastUpdated: null }),
    );
    render(<AnalyticsPage />);
    expect(screen.getByText('Loading analytics…')).toBeTruthy();
  });

  it('shows the error, not "no decisions yet", when the first load failed', () => {
    vi.mocked(useAnalytics).mockReturnValue(
      state({
        hasLoaded: false,
        lastUpdated: null,
        error: 'Server error (HTTP 500). Check the backend log for details.',
      }),
    );
    render(<AnalyticsPage />);
    expect(screen.getByRole('alert').textContent).toContain('HTTP 500');
    expect(screen.getByText(/Analytics are unavailable/)).toBeTruthy();
    expect(screen.queryByText(/No persisted decisions yet/)).toBeNull();
  });

  it('shows the empty state once loaded with no decisions', () => {
    vi.mocked(useAnalytics).mockReturnValue(state({}));
    render(<AnalyticsPage />);
    expect(screen.getByText(/No persisted decisions yet/)).toBeTruthy();
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('lists only sessions that have decisions in TOP SESSIONS', () => {
    vi.mocked(useAnalytics).mockReturnValue(
      state({
        totals: { ...EMPTY, total: 1, allow: 1 },
        sessions: [
          {
            session_id: 'empty-session',
            user_id: 1,
            created_at: null,
            ended_at: null,
            is_active: true,
            total_decisions: 0,
            avg_emotion_conf: null,
            avg_toxicity_conf: null,
            avg_fusion_score: null,
            dominant_action: null,
          },
          {
            session_id: 'up-1',
            user_id: 1,
            created_at: null,
            ended_at: null,
            is_active: false,
            total_decisions: 1,
            avg_emotion_conf: 0,
            avg_toxicity_conf: 0.95,
            avg_fusion_score: 0.05,
            dominant_action: 'allow',
          },
        ],
      }),
    );
    render(<AnalyticsPage />);
    expect(screen.getByText('up-1')).toBeTruthy();
    expect(screen.queryByText('empty-session')).toBeNull();
    expect(screen.getByText('95%')).toBeTruthy();
  });
});
