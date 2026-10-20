import React, { useEffect, useRef } from 'react';
import { MessageSquare } from 'lucide-react';
import type { TranscriptEvent } from '../../types';
import { ACTION_TEXT_COLORS, formatTimestamp } from '../../utils/formatters';
import { usePrefersReducedMotion } from '../../hooks/usePrefersReducedMotion';

interface LiveTranscriptProps {
  /** Lines oldest first, as `useLiveTranscript` keeps them. */
  lines: TranscriptEvent[];
  /** Shown under the empty state (e.g. why calm speech may be missing). */
  emptyHint?: React.ReactNode;
  className?: string;
}

/** Follow new lines only while the reader is within this many px of the bottom. */
const STICK_PX = 48;

const FLAGGED_STYLE: Record<string, string> = {
  warn: 'border-l-amber-500 text-amber-100/90',
  mask: 'border-l-purple-500 bg-purple-950/20 text-purple-100',
  mute: 'border-l-red-500 bg-red-950/25 text-red-100',
  flag: 'border-l-orange-500 bg-orange-950/20 text-orange-100',
};

/**
 * LiveTranscript
 *
 * Everything the backend transcribed this session (D22), newest last. Clean
 * lines are muted grey; warned, masked and muted ones are tinted and carry
 * their action. A partial line (the utterance so far, D23) is italic until the
 * whole-utterance line replaces it. Follows new lines unless the reader has scrolled up.
 */
const LiveTranscript: React.FC<LiveTranscriptProps> = ({ lines, emptyHint, className = '' }) => {
  const ref = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const reducedMotion = usePrefersReducedMotion();

  useEffect(() => {
    const el = ref.current;
    if (el && stick.current) el.scrollTo({ top: el.scrollHeight, behavior: reducedMotion ? 'auto' : 'smooth' });
  }, [lines, reducedMotion]);

  const onScroll = () => {
    const el = ref.current;
    if (el) stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < STICK_PX;
  };

  if (lines.length === 0) {
    return (
      <div className={`flex flex-col items-center justify-center gap-3 text-center ${className}`}>
        <MessageSquare className="h-8 w-8 text-white/50" aria-hidden="true" />
        <p className="text-sm text-white/50">Nothing transcribed yet</p>
        {emptyHint && <p className="max-w-sm text-xs text-white/50">{emptyHint}</p>}
      </div>
    );
  }

  return (
    <div
      ref={ref}
      onScroll={onScroll}
      role="log"
      aria-live="polite"
      aria-relevant="additions"
      aria-label="Live transcript, newest last"
      className={`overflow-y-auto ${className}`}
    >
      <ol className="flex flex-col gap-0.5">
        {lines.map((line) => {
          const clean = line.action === 'allow';
          return (
            <li
              key={line.id}
              data-action={line.action}
              className={`flex items-baseline gap-3 border-l-2 py-1.5 pl-3 pr-1 text-sm ${
                clean ? 'border-l-transparent text-white/50' : FLAGGED_STYLE[line.action] ?? FLAGGED_STYLE.flag
              }`}
            >
              <time dateTime={line.timestamp} className="shrink-0 font-mono text-xs tabular-nums text-white/40">
                {formatTimestamp(line.timestamp)}
              </time>
              <p className={`min-w-0 flex-1 break-words ${line.partial ? 'italic opacity-70' : ''}`}>
                {line.text || <span className="italic text-white/50">[no words recognised]</span>}
                {line.partial && <span aria-label="still speaking">…</span>}
              </p>
              {!clean && (
                <span
                  className={`shrink-0 rounded bg-white/5 px-1.5 py-0.5 text-xs font-semibold uppercase tracking-wider ${
                    ACTION_TEXT_COLORS[line.action] ?? 'text-orange-400'
                  }`}
                >
                  {line.action}
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
};

export default LiveTranscript;
