import type { Severity, Emotion } from '../types';

// ─── Time Formatting ─────────────────────────────────────────────────────────

export function formatTimestamp(iso: string): string {
  return new Date(iso).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString([], {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

export function formatDuration(startIso: string, endIso?: string): string {
  const start = new Date(startIso).getTime();
  const end = endIso ? new Date(endIso).getTime() : Date.now();
  const diffMs = end - start;
  const seconds = Math.floor(diffMs / 1000) % 60;
  const minutes = Math.floor(diffMs / 60000) % 60;
  const hours = Math.floor(diffMs / 3600000);

  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${seconds}s`;
  return `${seconds}s`;
}

// ─── Score Formatting ─────────────────────────────────────────────────────────

export function formatPercent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

export function formatScore(value: number): string {
  return value.toFixed(2);
}

// ─── Severity Helpers ─────────────────────────────────────────────────────────

export const SEVERITY_LABELS: Record<Severity, string> = {
  safe: 'Safe',
  warn: 'Warning',
  flag: 'Flagged',
  mute: 'Muted',
};

export const SEVERITY_COLORS: Record<Severity, string> = {
  safe: 'text-emerald-400',
  warn: 'text-amber-400',
  flag: 'text-orange-400',
  mute: 'text-red-500',
};

export const SEVERITY_BG: Record<Severity, string> = {
  safe: 'bg-emerald-500/15 border-emerald-500/30',
  warn: 'bg-amber-500/15 border-amber-500/30',
  flag: 'bg-orange-500/15 border-orange-500/30',
  mute: 'bg-red-500/15 border-red-500/30',
};

// ─── Action Colours ──────────────────────────────────────────────────────────
// One colour per decision action, used by every page and chart.

export const ACTION_HEX: Record<string, string> = {
  allow: '#34d399',
  warn: '#f59e0b',
  mask: '#a855f7',
  mute: '#ef4444',
  flag: '#f97316',
  flag_for_review: '#f97316',
};

export const ACTION_TEXT_COLORS: Record<string, string> = {
  allow: 'text-emerald-400',
  warn: 'text-amber-400',
  mask: 'text-purple-400',
  mute: 'text-red-400',
  flag: 'text-orange-400',
  flag_for_review: 'text-orange-400',
};

// ─── Emotion Helpers ──────────────────────────────────────────────────────────

export const EMOTION_LABELS: Record<Emotion, string> = {
  neutral: 'Neutral',
  angry: 'Angry',
  fear: 'Fear',
  sad: 'Sad',
  happy: 'Happy',
  disgust: 'Disgust',
  surprise: 'Surprise',
  contempt: 'Contempt',
  excited: 'Excited',
};

export const EMOTION_COLORS: Record<Emotion, string> = {
  neutral: '#94a3b8',
  angry: '#ef4444',
  fear: '#a855f7',
  sad: '#60a5fa',
  happy: '#34d399',
  disgust: '#f59e0b',
  surprise: '#fb923c',
  contempt: '#6366f1',
  excited: '#22d3ee',
};

export const EMOTION_EMOJI: Record<Emotion, string> = {
  neutral: '😐',
  angry: '😠',
  fear: '😨',
  sad: '😢',
  happy: '😊',
  disgust: '🤢',
  surprise: '😲',
  contempt: '😒',
  excited: '🤩',
};

// ─── Toxicity Helpers ─────────────────────────────────────────────────────────

/**
 * P(toxic) for display. Backend events carry it as `score`; their `confidence`
 * is the predicted label's confidence, so a confident `safe` would read ~100%.
 * Mock and demo events have no `score` and put P(toxic) in `confidence`.
 */
export function toxicityScore(t: { confidence: number; score?: number }): number {
  return t.score ?? t.confidence;
}

/** P(toxic) from a stored label and its confidence (history rows); mirrors the backend. */
export function labelToxicityScore(label: string, confidence: number): number {
  if (label === 'unknown') return 0;
  if (label === 'safe') return 1 - confidence;
  return confidence;
}

export function getToxicityColor(confidence: number): string {
  if (confidence < 0.3) return 'bg-emerald-500';
  if (confidence < 0.6) return 'bg-amber-500';
  if (confidence < 0.8) return 'bg-orange-500';
  return 'bg-red-500';
}

// ─── Session Helpers ──────────────────────────────────────────────────────────

export function truncate(text: string, maxLength = 80): string {
  if (text.length <= maxLength) return text;
  return `${text.slice(0, maxLength)}…`;
}
