import React from 'react';
import {
  ShieldCheck,
  ShieldAlert,
  ShieldX,
  ShieldOff,
  Info,
  Clock,
} from 'lucide-react';
import type { ModerationEvent } from '../../types';
import { EMOTION_EMOJI, toxicityScore } from '../../utils/formatters';

interface DecisionCardProps {
  /** The moderation event whose decision to display */
  event: ModerationEvent;
  /** Optional processing latency in milliseconds */
  processingMs?: number;
  /** Optional human-readable reason text from the decision engine */
  reason?: string;
  className?: string;
}

type DecisionConfig = {
  icon: React.ReactNode;
  bg: string;
  border: string;
  textAccent: string;
  label: string;
};

const DECISION_CONFIG: Record<string, DecisionConfig> = {
  allow: {
    icon: <ShieldCheck className="h-6 w-6" />,
    bg: 'bg-emerald-950/30',
    border: 'border-emerald-500/25',
    textAccent: 'text-emerald-400',
    label: 'ALLOW',
  },
  warn: {
    icon: <ShieldAlert className="h-6 w-6" />,
    bg: 'bg-amber-950/30',
    border: 'border-amber-500/25',
    textAccent: 'text-amber-400',
    label: 'WARN',
  },
  flag: {
    icon: <ShieldAlert className="h-6 w-6" />,
    bg: 'bg-orange-950/30',
    border: 'border-orange-500/25',
    textAccent: 'text-orange-400',
    label: 'FLAG',
  },
  mask: {
    icon: <ShieldOff className="h-6 w-6" />,
    bg: 'bg-violet-950/30',
    border: 'border-violet-500/25',
    textAccent: 'text-violet-400',
    label: 'MASK',
  },
  mute: {
    icon: <ShieldX className="h-6 w-6" />,
    bg: 'bg-red-950/30',
    border: 'border-red-500/25',
    textAccent: 'text-red-400',
    label: 'MUTE',
  },
  notify: {
    icon: <Info className="h-6 w-6" />,
    bg: 'bg-blue-950/30',
    border: 'border-blue-500/25',
    textAccent: 'text-blue-400',
    label: 'NOTIFY',
  },
};

/**
 * DecisionCard
 *
 * Displays the final moderation decision for a single event.
 * Shows the action (ALLOW / WARN / FLAG / MASK / MUTE / NOTIFY),
 * contributing emotion + toxicity scores, pipeline latency, and
 * an optional reason string from the decision engine.
 */
const DecisionCard: React.FC<DecisionCardProps> = ({
  event,
  processingMs,
  reason,
  className = '',
}) => {
  const cfg = DECISION_CONFIG[event.action] ?? DECISION_CONFIG.allow;
  const toxPct = Math.round(toxicityScore(event.toxicity) * 100);
  const emotionPct = Math.round(event.emotion.confidence * 100);

  return (
    <div
      role="region"
      aria-label={`Moderation decision: ${cfg.label}`}
      className={`flex flex-col gap-4 rounded-xl border ${cfg.border} ${cfg.bg} p-5 ${className}`}
    >
      {/* Decision headline */}
      <div className="flex items-center gap-4">
        <div className={`${cfg.textAccent}`} aria-hidden="true">
          {cfg.icon}
        </div>
        <div>
          <p className="text-xs font-medium tracking-widest text-white/30">MODERATION DECISION</p>
          <p className={`text-3xl font-black tracking-wider ${cfg.textAccent}`}>
            {cfg.label}
          </p>
        </div>

        {/* Latency badge */}
        {processingMs !== undefined && (
          <div className="ml-auto flex items-center gap-1.5 rounded-md border border-white/8 bg-white/4 px-3 py-1.5 text-xs tabular-nums text-white/40">
            <Clock className="h-3 w-3" aria-hidden="true" />
            {processingMs} ms
          </div>
        )}
      </div>

      {/* Contributing signals */}
      <div className="grid grid-cols-2 gap-3">
        {/* Emotion signal */}
        <div className="rounded-lg border border-white/8 bg-white/3 px-4 py-3">
          <p className="mb-1 text-xs font-medium tracking-widest text-white/30">EMOTION</p>
          <div className="flex items-baseline gap-2">
            <span className="text-lg">{EMOTION_EMOJI[event.emotion.emotion]}</span>
            <span className="text-base font-bold capitalize text-white/80">
              {event.emotion.emotion}
            </span>
            <span className="ml-auto text-xs tabular-nums text-white/35">
              {emotionPct}%
            </span>
          </div>
          {/* Confidence bar */}
          <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/8">
            <div
              className="h-full rounded-full bg-indigo-500"
              style={{ width: `${emotionPct}%` }}
            />
          </div>
        </div>

        {/* Toxicity signal */}
        <div className="rounded-lg border border-white/8 bg-white/3 px-4 py-3">
          <p className="mb-1 text-xs font-medium tracking-widest text-white/30">TOXICITY</p>
          <div className="flex items-baseline gap-2">
            <span
              className={`text-base font-bold tabular-nums ${
                toxPct > 60 ? 'text-red-400' : toxPct > 30 ? 'text-amber-400' : 'text-emerald-400'
              }`}
            >
              {toxPct}%
            </span>
            <span className="text-xs capitalize text-white/35">
              {event.toxicity.label.replace(/_/g, ' ')}
            </span>
          </div>
          {/* Confidence bar */}
          <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/8">
            <div
              className={`h-full rounded-full ${
                toxPct > 60 ? 'bg-red-500' : toxPct > 30 ? 'bg-amber-500' : 'bg-emerald-500'
              }`}
              style={{ width: `${toxPct}%` }}
            />
          </div>
        </div>
      </div>

      {/* Decision reason */}
      {reason && (
        <div className="flex items-start gap-2 rounded-lg border border-white/6 bg-white/3 px-4 py-3">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-white/25" aria-hidden="true" />
          <p className="text-xs leading-relaxed text-white/50">{reason}</p>
        </div>
      )}
    </div>
  );
};

export default DecisionCard;
