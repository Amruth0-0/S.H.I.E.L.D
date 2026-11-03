import { useCallback, useEffect, useRef, useState } from 'react';
import { getBiasReport, getFpFnRates, type BiasReport, type FpFnRates } from '../services/analytics.service';

interface MetricsState {
  rates: FpFnRates | null;
  bias: BiasReport | null;
  isLoading: boolean;
  /** True once one load succeeded; later failures keep the old data. */
  hasLoaded: boolean;
  error: string | null;
}

/**
 * useReviewMetrics
 *
 * Corpus-wide FP/FN rates (from human reviews) and the dialect bias report.
 * Both endpoints are moderator/admin only, so callers pass `enabled = false`
 * for other roles and nothing is requested.
 */
export function useReviewMetrics(enabled: boolean) {
  const [state, setState] = useState<MetricsState>({
    rates: null,
    bias: null,
    isLoading: enabled,
    hasLoaded: false,
    error: null,
  });
  const mounted = useRef(true);

  const refresh = useCallback(async () => {
    if (!enabled) return;
    setState((prev) => ({ ...prev, isLoading: true }));
    try {
      const [rates, bias] = await Promise.all([getFpFnRates(), getBiasReport()]);
      if (!mounted.current) return;
      setState({ rates: rates.rates, bias, isLoading: false, hasLoaded: true, error: null });
    } catch (err) {
      if (!mounted.current) return;
      setState((prev) => ({
        ...prev,
        isLoading: false,
        error: err instanceof Error ? err.message : 'Failed to load review metrics.',
      }));
    }
  }, [enabled]);

  useEffect(() => {
    mounted.current = true;
    void refresh();
    return () => {
      mounted.current = false;
    };
  }, [refresh]);

  return { ...state, refresh };
}
