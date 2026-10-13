import React from 'react';
import { CheckCircle, ShieldCheck } from 'lucide-react';

import StatusCard from '../StatusCard';
import type { AudioUploadResult, ModerationEvent } from '../../types';
import { EMOTION_EMOJI, SEVERITY_COLORS, toxicityScore } from '../../utils/formatters';

interface UploadResultPanelProps {
  result: AudioUploadResult;
}

type CardVariant = 'safe' | 'warn' | 'flag' | 'mute';

function severityVariant(severity: string): CardVariant {
  return severity === 'mute' || severity === 'flag' || severity === 'warn' ? severity : 'safe';
}

/** "😠 angry" — unknown labels (e.g. a new SER class) get no emoji instead of "undefined". */
function emotionLabel(emotion: string): string {
  const emoji = EMOTION_EMOJI[emotion as keyof typeof EMOTION_EMOJI];
  return emoji ? `${emoji} ${emotion}` : emotion;
}

function formatSeconds(sec: number | undefined): string {
  return `${(sec ?? 0).toFixed(1)} s`;
}

function DecisionRow({ event }: { event: ModerationEvent }) {
  const hasRange = (event.endSec ?? 0) > 0;
  return (
    <li className="flex items-start gap-3 border-t border-white/5 py-2 first:border-t-0">
      <span className="w-24 shrink-0 font-mono text-xs tabular-nums text-white/35">
        {hasRange ? `${formatSeconds(event.startSec)}–${formatSeconds(event.endSec)}` : 'text'}
      </span>
      <span
        className={`w-12 shrink-0 text-xs font-semibold uppercase ${SEVERITY_COLORS[event.severity] ?? 'text-white/60'}`}
      >
        {event.action}
      </span>
      <span className="min-w-0 flex-1 text-xs text-white/60">
        {event.transcript ? (
          `"${event.transcript}"`
        ) : (
          <span className="text-white/30">(no transcript)</span>
        )}
        {event.reason && <span className="block text-white/30">{event.reason}</span>}
      </span>
    </li>
  );
}

/**
 * UploadResultPanel
 *
 * Shows the POST /sessions/{id}/analyze (or /analyze-text) result: the most
 * severe decision as a summary plus every decision with its time range.
 * A result without decisions (no speech, or nothing triggered moderation)
 * gets its own "nothing to moderate" state instead of empty toxicity cards.
 */
const UploadResultPanel: React.FC<UploadResultPanelProps> = ({ result }) => {
  const events = result.events ?? [];
  const audioSummary =
    (result.durationSec ?? 0) > 0
      ? `${formatSeconds(result.durationSec)} of audio · ${result.speechChunks ?? 0} of ${result.chunksAnalyzed ?? 0} chunks contained speech`
      : null;

  if (events.length === 0) {
    return (
      <div
        className="flex flex-col gap-3 rounded-xl border border-emerald-500/20 bg-emerald-950/10 p-5"
        data-testid="upload-result-empty"
      >
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-5 w-5 text-emerald-400" aria-hidden="true" />
          <p className="text-sm font-semibold text-white">Nothing to moderate</p>
        </div>
        <p className="text-xs leading-relaxed text-white/50">
          {result.reason || 'No decision was triggered for this file.'}
        </p>
        {audioSummary && <p className="text-xs text-white/30">{audioSummary}</p>}
        {(result.speechChunks ?? 0) === 0 && (result.chunksAnalyzed ?? 0) > 0 && (
          <p className="text-xs text-white/30">
            Check that the file contains audible speech and is not silent or very quiet.
          </p>
        )}
      </div>
    );
  }

  const toxPct = Math.round(toxicityScore(result.toxicity) * 100);
  const emotionPct = Math.round(result.emotion.confidence * 100);
  const variant = severityVariant(result.severity);

  return (
    <div className="flex flex-col gap-4 rounded-xl border border-white/8 bg-white/3 p-5">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/6 pb-4">
        <div className="flex items-center gap-2">
          <CheckCircle className="h-5 w-5 text-emerald-400" aria-hidden="true" />
          <p className="text-sm font-semibold text-white">Analysis Complete</p>
        </div>
        <span
          className={`rounded px-2 py-0.5 text-xs font-medium uppercase tracking-wider ${SEVERITY_COLORS[result.severity] ?? 'text-white/60'}`}
        >
          {result.action}
        </span>
      </div>

      {/* Transcript */}
      {result.transcript && (
        <div className="rounded-lg border border-white/6 bg-white/2 px-4 py-3">
          <p className="mb-1 text-xs font-medium tracking-widest text-white/30">TRANSCRIPT</p>
          <p className="text-sm leading-relaxed text-white/80">"{result.transcript}"</p>
        </div>
      )}

      {/* Decision engine explanation */}
      {result.reason && <p className="text-xs leading-relaxed text-white/50">{result.reason}</p>}
      {audioSummary && <p className="text-xs text-white/30">{audioSummary}</p>}

      {/* Metrics grid — the most severe decision */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <StatusCard
          label="Emotion"
          value={emotionLabel(result.emotion.emotion)}
          sublabel={`${emotionPct}% confidence`}
          variant="neutral"
        />
        <StatusCard
          label="Toxicity"
          value={`${toxPct}%`}
          sublabel={result.toxicity.label.replace(/_/g, ' ')}
          variant={variant}
        />
        <StatusCard
          label="Decision"
          value={result.action.toUpperCase()}
          sublabel={`Severity: ${result.severity}`}
          variant={variant}
        />
      </div>

      {/* Every decision */}
      <div>
        <p className="mb-1 text-xs font-medium tracking-widest text-white/30">
          {events.length} DECISION{events.length === 1 ? '' : 'S'}
        </p>
        <ul aria-label="Moderation decisions">
          {events.map((event) => (
            <DecisionRow key={event.id} event={event} />
          ))}
        </ul>
      </div>
    </div>
  );
};

export default UploadResultPanel;
