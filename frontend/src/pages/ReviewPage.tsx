/**
 * ReviewPage.tsx
 * ──────────────
 * Human-in-the-loop review of saved moderation decisions.
 *
 *   Queue    — decisions from the caller's sessions (admins: everyone's);
 *              mark each correct, false positive (flagging action) or false
 *              negative (allow), with an optional note → POST /analytics/fp-fn/reviews.
 *   Metrics  — moderators and admins only: FP/FN rates over reviewed decisions and the
 *              dialect bias report (/analytics/fp-fn/rates, /analytics/bias/report).
 */

import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { RefreshCw } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell, ResponsiveContainer } from 'recharts';

import { useAuth } from '../context/AuthContext';
import { usePrefersReducedMotion } from '../hooks/usePrefersReducedMotion';
import {
  QUEUE_SESSION_LIMIT,
  QUEUE_DECISIONS_PER_SESSION,
  errorVerdictFor,
  needsReview,
  useReviewQueue,
  verdictOf,
  type ReviewItem,
  type Verdict,
} from '../hooks/useReviewQueue';
import { useReviewMetrics } from '../hooks/useReviewMetrics';
import type { BiasReport, FpFnRates } from '../services/analytics.service';
import type { HistoryDecision } from '../services/history.service';
import type { Emotion } from '../types';
import { EMOTION_EMOJI, EMOTION_LABELS, labelToxicityScore } from '../utils/formatters';
import DemoDataNote from '../components/DemoDataNote';

// ── Helpers ───────────────────────────────────────────────────────────────────

const ACTION_BADGE: Record<string, string> = {
  allow: 'bg-emerald-500/15 text-emerald-400',
  warn: 'bg-amber-500/15 text-amber-400',
  mute: 'bg-red-500/15 text-red-400',
  mask: 'bg-purple-500/15 text-purple-400',
  flag: 'bg-orange-500/15 text-orange-400',
  flag_for_review: 'bg-orange-500/15 text-orange-400',
};

const VERDICT_LABELS: Record<ReturnType<typeof verdictOf>, string> = {
  correct: 'Correct',
  false_positive: 'False positive',
  false_negative: 'False negative',
  action_corrected: 'Action corrected',
};

const VERDICT_BADGE: Record<ReturnType<typeof verdictOf>, string> = {
  correct: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
  false_positive: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
  false_negative: 'border-red-500/30 bg-red-500/10 text-red-300',
  action_corrected: 'border-indigo-500/30 bg-indigo-500/10 text-indigo-300',
};

/** Actions a reviewer can say an allowed decision should have been. */
const FN_ACTIONS = ['mask', 'mute', 'warn', 'flag_for_review'] as const;

function pct(value: number | null | undefined): string {
  return value == null || Number.isNaN(value) ? '—' : `${Math.round(value * 100)}%`;
}

function ciLabel(ci: [number, number] | null): string | undefined {
  return ci ? `95% CI ${pct(ci[0])}–${pct(ci[1])}` : undefined;
}

function fmtTime(d: HistoryDecision): string {
  return new Date(d.timestamp * 1000).toLocaleString([], {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
}

function actionLabel(action: string): string {
  return action === 'flag_for_review' ? 'flag' : action;
}

type Filter = 'needs_review' | 'unreviewed' | 'reviewed';

const FILTERS: { id: Filter; label: string; hint: string }[] = [
  { id: 'needs_review', label: 'Needs review', hint: 'Unreviewed masked, muted and flagged decisions' },
  { id: 'unreviewed', label: 'All unreviewed', hint: 'Every unreviewed decision, including allowed ones (false negatives)' },
  { id: 'reviewed', label: 'Reviewed', hint: 'Decisions that already have a review' },
];

function matches(item: ReviewItem, filter: Filter): boolean {
  if (filter === 'reviewed') return item.review !== null;
  if (item.review !== null) return false;
  return filter === 'unreviewed' || needsReview(item.decision.action);
}

// ── Stat cell (same look as Analytics) ────────────────────────────────────────

function StatCell({
  label,
  value,
  sub,
  valueColor = 'text-white',
}: {
  label: string;
  value: string | number;
  sub?: string;
  valueColor?: string;
}) {
  return (
    <div className="border border-white/6 bg-white/3 px-6 py-4">
      <p className="text-xs font-medium tracking-widest text-white/50">{label}</p>
      <p className={`mt-1 text-2xl font-black tabular-nums ${valueColor}`}>{value}</p>
      {sub && <p className="mt-0.5 text-[11px] tabular-nums text-white/50">{sub}</p>}
    </div>
  );
}

// ── Queue row ─────────────────────────────────────────────────────────────────

interface RowProps {
  item: ReviewItem;
  pending: boolean;
  disabled: boolean;
  error: string | undefined;
  onSubmit: (decision: HistoryDecision, verdict: Verdict, opts: { note?: string; correctAction?: string }) => void;
}

function ReviewRow({ item, pending, disabled, error, onSubmit }: RowProps) {
  const { decision: d, review } = item;
  const [note, setNote] = useState('');
  const [correctAction, setCorrectAction] = useState<string>('mask');
  const errorVerdict = errorVerdictFor(d.action);
  const tox = labelToxicityScore(d.toxicity_label, d.toxicity_confidence);
  const emotion = d.emotion as Emotion;
  const noteId = `review-note-${d.id}`;

  return (
    <tr className="border-b border-white/4 align-top text-xs hover:bg-white/2">
      <td className="whitespace-nowrap px-5 py-3 tabular-nums text-white/50">{fmtTime(d)}</td>
      <td className="px-5 py-3">
        <Link
          to={`/history/${encodeURIComponent(d.session_id)}`}
          title={d.session_id}
          className="font-mono text-indigo-300 hover:underline"
        >
          {d.session_id.slice(0, 8)}…
        </Link>
      </td>
      <td className="px-5 py-3">
        <span className={`rounded px-1.5 py-0.5 font-semibold uppercase tracking-wide ${ACTION_BADGE[d.action] ?? 'bg-white/6 text-white/60'}`}>
          {actionLabel(d.action)}
        </span>
      </td>
      <td className="whitespace-nowrap px-5 py-3 text-white/60">
        <span aria-hidden="true">{EMOTION_EMOJI[emotion] ?? ''} </span>
        {EMOTION_LABELS[emotion] ?? d.emotion}
      </td>
      <td className="px-5 py-3 tabular-nums">
        <span className={tox > 0.6 ? 'text-red-400' : tox > 0.3 ? 'text-amber-400' : 'text-emerald-400'}>
          {Math.round(tox * 100)}%
        </span>
      </td>
      <td className="max-w-xs px-5 py-3 text-white/70">
        {d.transcript || <span className="italic text-white/50">[no transcript]</span>}
        {d.reason && <p className="mt-1 text-[11px] text-white/40">{d.reason}</p>}
      </td>
      <td className="min-w-[17rem] px-5 py-3">
        {item.reviewUnavailable ? (
          <span className="text-white/50">Review unavailable. Refresh to retry.</span>
        ) : review ? (
          <div className="flex flex-col gap-1">
            <span className={`w-fit rounded border px-1.5 py-0.5 font-semibold ${VERDICT_BADGE[verdictOf(review, d.action)]}`}>
              {VERDICT_LABELS[verdictOf(review, d.action)]}
              {!review.is_correct && review.correct_action && ` → ${actionLabel(review.correct_action)}`}
            </span>
            <span className="text-[11px] text-white/50">by {review.reviewer}</span>
            {review.notes && <span className="text-[11px] text-white/60">“{review.notes}”</span>}
          </div>
        ) : (
          <form
            className="flex flex-col gap-1.5"
            aria-label={`Review decision ${d.id}`}
            onSubmit={(e) => e.preventDefault()}
          >
            <label htmlFor={noteId} className="sr-only">Note for decision {d.id} (optional)</label>
            <input
              id={noteId}
              type="text"
              value={note}
              maxLength={500}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Note (optional)"
              disabled={disabled}
              className="rounded-md border border-white/10 bg-white/4 px-2 py-1 text-xs text-white/80 placeholder:text-white/40 focus:border-indigo-500/60 focus:outline-none disabled:opacity-50"
            />
            <div className="flex flex-wrap items-center gap-1">
              <button
                type="button"
                disabled={disabled}
                onClick={() => onSubmit(d, 'correct', { note })}
                className="rounded border border-emerald-500/30 px-2 py-1 text-xs text-emerald-300 transition hover:bg-emerald-500/10 disabled:opacity-40"
              >
                Correct
              </button>
              <button
                type="button"
                disabled={disabled}
                onClick={() => onSubmit(d, errorVerdict, { note, correctAction })}
                title={
                  errorVerdict === 'false_positive'
                    ? 'The speech was fine; this should have been allowed'
                    : 'This was allowed but should have been acted on'
                }
                className={`rounded border px-2 py-1 text-xs transition disabled:opacity-40 ${
                  errorVerdict === 'false_positive'
                    ? 'border-amber-500/30 text-amber-300 hover:bg-amber-500/10'
                    : 'border-red-500/30 text-red-300 hover:bg-red-500/10'
                }`}
              >
                {VERDICT_LABELS[errorVerdict]}
              </button>
              {errorVerdict === 'false_negative' && (
                <>
                  <label htmlFor={`review-action-${d.id}`} className="sr-only">Should have been</label>
                  <select
                    id={`review-action-${d.id}`}
                    value={correctAction}
                    disabled={disabled}
                    onChange={(e) => setCorrectAction(e.target.value)}
                    className="rounded border border-white/10 bg-black px-1.5 py-1 text-xs text-white/70"
                  >
                    {FN_ACTIONS.map((a) => (
                      <option key={a} value={a}>should be {actionLabel(a)}</option>
                    ))}
                  </select>
                </>
              )}
            </div>
            {pending && <span role="status" className="text-[11px] text-white/50">Saving…</span>}
            {error && <span role="alert" className="text-[11px] text-red-300">{error}</span>}
          </form>
        )}
      </td>
    </tr>
  );
}

// ── Metrics (moderator / admin) ───────────────────────────────────────────────

const OUTCOME_COLORS = { TP: '#34d399', TN: '#38bdf8', FP: '#f59e0b', FN: '#ef4444' } as const;

const tooltipStyle = {
  contentStyle: {
    background: '#0a0a0a',
    border: '1px solid rgba(255,255,255,0.08)',
    borderRadius: '6px',
    fontSize: '11px',
    color: '#e2e8f0',
  },
};

function RatesPanel({ rates }: { rates: FpFnRates }) {
  const reducedMotion = usePrefersReducedMotion();
  const outcomes = [
    { name: 'TP', label: 'True positive', count: rates.tp },
    { name: 'FP', label: 'False positive', count: rates.fp },
    { name: 'TN', label: 'True negative', count: rates.tn },
    { name: 'FN', label: 'False negative', count: rates.fn },
  ] as const;

  return (
    <>
      <div className="grid grid-cols-3 divide-x divide-white/6 border-b border-white/6 md:grid-cols-6">
        <StatCell label="REVIEWED" value={rates.reviewed_count} />
        <StatCell label="FALSE POS. RATE" value={pct(rates.fpr)} sub={ciLabel(rates.fpr_ci_95)} valueColor="text-amber-300" />
        <StatCell label="FALSE NEG. RATE" value={pct(rates.fnr)} sub={ciLabel(rates.fnr_ci_95)} valueColor="text-red-300" />
        <StatCell label="PRECISION" value={pct(rates.precision)} />
        <StatCell label="RECALL" value={pct(rates.recall)} />
        <StatCell label="F1" value={rates.f1 == null ? '—' : rates.f1.toFixed(2)} />
      </div>
      {rates.reviewed_count === 0 ? (
        <div className="flex h-32 items-center justify-center border-b border-white/6">
          <p className="text-sm text-white/50">No decisions reviewed yet. Rates appear after the first review.</p>
        </div>
      ) : (
        <div className="border-b border-white/6 px-8 py-6">
          <p className="mb-4 text-xs font-medium tracking-widest text-white/60">REVIEW OUTCOMES</p>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={outcomes} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
              <XAxis dataKey="label" tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.4)' }} tickLine={false} axisLine={false} />
              <YAxis allowDecimals={false} tick={{ fontSize: 9, fill: 'rgba(255,255,255,0.2)' }} tickLine={false} axisLine={false} />
              <Tooltip {...tooltipStyle} formatter={(v) => [Number(v), 'Decisions']} />
              <Bar isAnimationActive={!reducedMotion} dataKey="count" radius={[2, 2, 0, 0]}>
                {outcomes.map((o) => (
                  <Cell key={o.name} fill={OUTCOME_COLORS[o.name]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="mt-2 text-[11px] text-white/50">
            Rates use the latest verdict for each reviewed, saved decision. They exclude decisions without a saved review. Intervals are 95% Wilson score intervals.
          </p>
        </div>
      )}
    </>
  );
}

function BiasPanel({ bias }: { bias: BiasReport }) {
  const rows = [
    { group: 'AAVE (proxy)', count: bias.aave_count, flagging: pct(bias.aave_flagging_rate), fpr: pct(bias.aave_fpr) },
    { group: 'SAE (proxy)', count: bias.sae_count, flagging: pct(bias.sae_flagging_rate), fpr: pct(bias.sae_fpr) },
    { group: 'Gap', count: null, flagging: pct(bias.flagging_rate_gap), fpr: pct(bias.fpr_gap) },
  ];
  return (
    <div className="border-b border-white/6 px-8 py-6">
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <p className="text-xs font-medium tracking-widest text-white/60">DIALECT BIAS REPORT</p>
        <span
          className={`rounded border px-1.5 py-0.5 text-[11px] font-semibold ${
            bias.is_conclusive
              ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
              : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
          }`}
        >
          {bias.is_conclusive ? 'Conclusive' : 'Inconclusive'}
        </span>
        <span className="text-[11px] text-white/50">
          {bias.total_evaluated} evaluated · {bias.uncertain_count} uncertain
          {bias.flagging_chi2_pvalue != null && ` · χ² p = ${bias.flagging_chi2_pvalue.toFixed(3)}`}
        </span>
      </div>
      <table className="w-full max-w-xl text-left text-xs">
        <caption className="sr-only">Flagging rate and false-positive rate by dialect group</caption>
        <thead className="text-white/50">
          <tr>
            <th scope="col" className="pb-2 font-medium">Group</th>
            <th scope="col" className="pb-2 text-right font-medium">Utterances</th>
            <th scope="col" className="pb-2 text-right font-medium">Flagging rate</th>
            <th scope="col" className="pb-2 text-right font-medium">False-positive rate</th>
          </tr>
        </thead>
        <tbody className="text-white/70">
          {rows.map((r) => (
            <tr key={r.group} className="border-t border-white/5">
              <th scope="row" className="py-1.5 font-normal">{r.group}</th>
              <td className="py-1.5 text-right tabular-nums">{r.count ?? '—'}</td>
              <td className="py-1.5 text-right tabular-nums">{r.flagging}</td>
              <td className="py-1.5 text-right tabular-nums">{r.fpr}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {bias.inconclusiveness_reasons.length > 0 && (
        <ul className="mt-3 list-disc pl-5 text-[11px] text-amber-200/80">
          {bias.inconclusiveness_reasons.map((r) => <li key={r}>{r}</li>)}
        </ul>
      )}
      {bias.proxy_limitations.length > 0 && (
        <details className="mt-3 text-[11px] text-white/50">
          <summary className="cursor-pointer text-white/60">Proxy limitations</summary>
          <ul className="mt-1 list-disc pl-5">
            {bias.proxy_limitations.map((l) => <li key={l}>{l}</li>)}
          </ul>
        </details>
      )}
    </div>
  );
}

/** `reloadToken` changes after each saved review, so the rates include it. */
function MetricsSection({ reloadToken }: { reloadToken: number }) {
  const { rates, bias, isLoading, hasLoaded, error, refresh } = useReviewMetrics(true);
  useEffect(() => {
    if (reloadToken > 0) void refresh();
  }, [reloadToken, refresh]);
  return (
    <section aria-labelledby="review-metrics-heading" className="border-t border-white/6">
      <div className="flex items-center justify-between border-b border-white/6 px-8 py-3">
        <h2 id="review-metrics-heading" className="text-xs font-medium tracking-widest text-white/60">
          QUALITY METRICS · REVIEWED SAVED DECISIONS (MODERATORS & ADMINS)
        </h2>
        <button
          id="review-metrics-refresh"
          onClick={() => void refresh()}
          disabled={isLoading}
          className="flex items-center gap-1.5 rounded-md border border-white/10 px-3 py-1 text-xs text-white/60 transition hover:border-white/20 hover:text-white/70 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh metrics
        </button>
      </div>
      {error && (
        <div role="alert" className="mx-8 mt-4 rounded-lg border border-red-500/20 bg-red-950/20 px-4 py-2.5 text-xs text-red-300">
          Could not load review metrics: {error}
        </div>
      )}
      {!hasLoaded ? (
        <div className="flex h-32 items-center justify-center">
          <p className="text-sm text-white/50" role={isLoading ? 'status' : undefined}>
            {isLoading ? 'Loading review metrics…' : 'Review metrics are unavailable until the backend responds.'}
          </p>
        </div>
      ) : (
        <>
          {rates && <RatesPanel rates={rates} />}
          {bias && <BiasPanel bias={bias} />}
        </>
      )}
    </section>
  );
}

// ── Page ──────────────────────────────────────────────────────────────────────

const ReviewPage: React.FC = () => {
  const { user } = useAuth();
  const role = user?.role ?? 'user';
  const canSeeMetrics = role === 'moderator' || role === 'admin';
  const {
    items, sessionsScanned, sessionsTotal, sessionOffset, decisionOffset, hasOlderDecisions, loadPage,
    isLoading, hasLoaded, error, pending, rowErrors, refresh, submit,
  } = useReviewQueue();
  const busy = isLoading || pending.size > 0;
  const hasNoSavedDecisions = !error && sessionOffset === 0 && decisionOffset === 0
    && sessionsTotal <= QUEUE_SESSION_LIMIT && !hasOlderDecisions;
  const [filter, setFilter] = useState<Filter>('needs_review');
  // Bumped after each saved review so the metrics section reloads.
  const [savedReviews, setSavedReviews] = useState(0);

  const counts = useMemo(
    () => Object.fromEntries(FILTERS.map((f) => [f.id, items.filter((i) => matches(i, f.id)).length])) as Record<Filter, number>,
    [items],
  );
  const visible = useMemo(() => items.filter((i) => matches(i, filter)), [items, filter]);

  const handleSubmit: RowProps['onSubmit'] = (decision, verdict, opts) => {
    void submit(decision, verdict, opts).then((ok) => {
      if (ok && canSeeMetrics) setSavedReviews((k) => k + 1);
    });
  };

  const scope = role === 'admin' ? 'ALL USERS’ SESSIONS' : 'YOUR SESSIONS';

  return (
    <div className="flex flex-col gap-0">
      <DemoDataNote />
      <div className="flex items-center justify-between border-b border-white/6 px-8 py-5">
        <div>
          <h1 className="text-2xl font-black text-white">Review</h1>
          <p className="mt-0.5 text-xs font-medium tracking-widest text-white/50">
            HUMAN REVIEW OF MODERATION DECISIONS · {scope}
          </p>
        </div>
        <button
          id="review-refresh-button"
          onClick={() => void refresh()}
          disabled={busy}
          className="flex items-center gap-1.5 rounded-md border border-white/10 px-3 py-1.5 text-xs text-white/60 transition hover:border-white/20 hover:text-white/70 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh
        </button>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/6 px-8 py-3">
        <div role="group" aria-label="Filter decisions" className="flex gap-1">
          {FILTERS.map((f) => (
            <button
              key={f.id}
              type="button"
              aria-pressed={filter === f.id}
              title={f.hint}
              onClick={() => setFilter(f.id)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                filter === f.id ? 'bg-indigo-600 text-white' : 'text-white/60 hover:bg-white/6 hover:text-white/80'
              }`}
            >
              {f.label} <span className="tabular-nums opacity-70">({hasLoaded ? counts[f.id] : '…'})</span>
            </button>
          ))}
        </div>
        {hasLoaded && (
          <p className="text-[11px] text-white/50">
            {sessionsScanned > 0
              ? `Sessions ${sessionOffset + 1}–${sessionOffset + sessionsScanned} of ${sessionsTotal}.`
              : 'No sessions on this page.'}
            {role === 'moderator' && ' Moderators can review any decision, but only their own sessions are listed here.'}
          </p>
        )}
      </div>

      {hasLoaded && (
        <div className="flex flex-wrap gap-x-6 gap-y-2 border-b border-white/6 px-8 py-3 text-xs text-white/60">
          {(sessionOffset > 0 || sessionOffset + QUEUE_SESSION_LIMIT < sessionsTotal) && (
            <div role="group" aria-label="Session pages" className="flex gap-3">
              <button type="button" disabled={busy || sessionOffset === 0}
                className="hover:text-white disabled:opacity-40"
                onClick={() => void loadPage(sessionOffset - QUEUE_SESSION_LIMIT, 0)}>Newer sessions</button>
              <button type="button" disabled={busy || sessionOffset + QUEUE_SESSION_LIMIT >= sessionsTotal}
                className="hover:text-white disabled:opacity-40"
                onClick={() => void loadPage(sessionOffset + QUEUE_SESSION_LIMIT, 0)}>Older sessions</button>
            </div>
          )}
          {(decisionOffset > 0 || hasOlderDecisions) && (
            <div role="group" aria-label="Decision pages within these sessions" className="flex gap-3">
              <button type="button" disabled={busy || decisionOffset === 0}
                className="hover:text-white disabled:opacity-40"
                onClick={() => void loadPage(sessionOffset, decisionOffset - QUEUE_DECISIONS_PER_SESSION)}>Newer decisions</button>
              <button type="button" disabled={busy || !hasOlderDecisions}
                className="hover:text-white disabled:opacity-40"
                onClick={() => void loadPage(sessionOffset, decisionOffset + QUEUE_DECISIONS_PER_SESSION)}>Older decisions</button>
            </div>
          )}
        </div>
      )}

      {error && (
        <div role="alert" className="mx-8 mt-4 rounded-lg border border-red-500/20 bg-red-950/20 px-4 py-2.5 text-xs text-red-300">
          Could not load the review queue: {error}
        </div>
      )}

      {!hasLoaded ? (
        <div className="flex h-40 items-center justify-center">
          <p className="text-sm text-white/50" role={isLoading ? 'status' : undefined}>
            {isLoading ? 'Loading review queue…' : 'The review queue is unavailable until the backend responds. Use Refresh to try again.'}
          </p>
        </div>
      ) : visible.length === 0 ? (
        <div className="flex h-40 items-center justify-center">
          <p className="text-sm text-white/50">
            {items.length === 0
              ? hasNoSavedDecisions
                ? 'No saved decisions yet. Start a live session or upload audio, then review its decisions here.'
                : 'No decisions are available on this page.'
              : filter === 'reviewed'
                ? 'Nothing reviewed yet.'
                : 'Nothing left to review on this page.'}
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="sr-only">Moderation decisions to review</caption>
            <thead>
              <tr className="border-b border-white/6">
                {['TIME', 'SESSION', 'ACTION', 'EMOTION', 'TOXICITY', 'TRANSCRIPT', 'REVIEW'].map((col) => (
                  <th key={col} scope="col" className="px-5 py-2.5 text-left text-xs font-medium tracking-widest text-white/50">
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visible.map((item) => (
                <ReviewRow
                  key={item.decision.id}
                  item={item}
                  pending={pending.has(item.decision.id)}
                  disabled={isLoading || pending.has(item.decision.id)}
                  error={rowErrors[item.decision.id]}
                  onSubmit={handleSubmit}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}

      {canSeeMetrics && <MetricsSection reloadToken={savedReviews} />}
    </div>
  );
};

export default ReviewPage;
