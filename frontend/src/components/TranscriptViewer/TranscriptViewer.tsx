import React, { useRef } from 'react';
import { MessageSquare } from 'lucide-react';
import type { ModerationEvent } from '../../types';
import { formatTimestamp, SEVERITY_COLORS, toxicityScore } from '../../utils/formatters';

interface TranscriptViewerProps {
  /** Ordered list of moderation events to display as timestamped transcript lines */
  events: ModerationEvent[];
  /** If set, auto-scrolls to and highlights this event ID */
  highlightedId?: string;
  className?: string;
}

/**
 * TranscriptViewer
 *
 * Scrollable timestamped transcript panel that highlights flagged / muted
 * utterances with a coloured left border and background tint.
 * Clicking a segment scrolls it into view in the parent if needed.
 */
const TranscriptViewer: React.FC<TranscriptViewerProps> = ({
  events,
  highlightedId,
  className = '',
}) => {
  const containerRef = useRef<HTMLDivElement>(null);

  const highlightedRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to highlighted event when it changes
  React.useEffect(() => {
    if (highlightedId && highlightedRef.current) {
      highlightedRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [highlightedId]);

  if (events.length === 0) {
    return (
      <div
        className={`flex flex-col items-center justify-center gap-3 rounded-xl border border-white/6 bg-white/2 py-10 ${className}`}
      >
        <MessageSquare className="h-7 w-7 text-white/50" />
        <p className="text-sm text-white/50">No transcript yet</p>
        <p className="text-xs text-white/50">Start a moderation session to see utterances here.</p>
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      role="log"
      aria-label="Moderation transcript"
      aria-live="polite"
      className={`flex flex-col gap-0 overflow-y-auto rounded-xl border border-white/6 bg-white/2 ${className}`}
    >
      {events.map((event) => {

        const isFlagged = event.severity === 'flag' || event.severity === 'mute';
        const isWarn = event.severity === 'warn';
        const isHighlighted = event.id === highlightedId;

        return (
          <div
            key={event.id}
            ref={isHighlighted ? highlightedRef : undefined}
            className={`group flex flex-col gap-1.5 border-b border-white/4 px-5 py-3 last:border-b-0 transition-colors duration-200 ${
              isFlagged
                ? 'border-l-2 border-l-red-500 bg-red-950/10'
                : isWarn
                  ? 'border-l-2 border-l-amber-500 bg-amber-950/8'
                  : isHighlighted
                    ? 'bg-indigo-950/15'
                    : 'hover:bg-white/2'
            }`}
          >
            {/* Header row */}
            <div className="flex items-center gap-3">
              <time className="shrink-0 font-mono text-xs tabular-nums text-white/50">
                [{formatTimestamp(event.timestamp)}]
              </time>

              {/* Severity pill */}
              <span
                className={`shrink-0 rounded px-1.5 py-0.5 text-xs font-semibold uppercase tracking-wider ${SEVERITY_COLORS[event.severity]} bg-white/4`}
              >
                {event.action}
              </span>

              {/* Toxicity pct */}
              <span
                className={`ml-auto shrink-0 text-xs tabular-nums ${
                  toxicityScore(event.toxicity) > 0.6
                    ? 'text-red-400'
                    : toxicityScore(event.toxicity) > 0.3
                      ? 'text-amber-400'
                      : 'text-white/50'
                }`}
              >
                {Math.round(toxicityScore(event.toxicity) * 100)}% toxic
              </span>
            </div>

            {/* Transcript text */}
            {event.transcript ? (
              <p
                className={`text-sm leading-relaxed ${
                  isFlagged
                    ? 'text-red-200/80'
                    : isWarn
                      ? 'text-amber-200/80'
                      : 'text-white/65'
                }`}
              >
                {isFlagged ? (
                  // Wrap flagged utterance in a subtle highlight span
                  <mark className="rounded bg-red-500/10 px-0.5 not-italic text-red-200/80">
                    &ldquo;{event.transcript}&rdquo;
                  </mark>
                ) : (
                  <>&ldquo;{event.transcript}&rdquo;</>
                )}
              </p>
            ) : (
              <p className="text-sm italic text-white/50">[audio only — no transcript]</p>
            )}

            {/* Metadata footer */}
            <div className="flex items-center gap-3 text-xs text-white/50">
              <span>Emotion: <span className="text-white/60">{event.emotion.emotion}</span></span>
              <span>·</span>
              <span>Toxicity label: <span className="text-white/60">{event.toxicity.label.replace(/_/g, ' ')}</span></span>
            </div>
          </div>
        );
      })}
    </div>
  );
};

export default TranscriptViewer;
