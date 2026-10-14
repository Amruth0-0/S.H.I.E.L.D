import React, { useState } from 'react';
import { Download, FileText, Code } from 'lucide-react';
import type { ModerationEvent, Session } from '../../types';
import { formatTimestamp, formatDate, toxicityScore } from '../../utils/formatters';

interface ExportButtonProps {
  /** The moderation events to export */
  events: ModerationEvent[];
  /** Optional active session for metadata */
  session?: Session | null;
  /** Compact button mode — shows just an icon */
  compact?: boolean;
  className?: string;
}

type ExportFormat = 'json' | 'txt';

/**
 * Generates a plain-text moderation report.
 */
function buildTextReport(events: ModerationEvent[], session?: Session | null): string {
  const lines: string[] = [
    '══════════════════════════════════════════════',
    '  S.H.I.E.L.D. MODERATION REPORT',
    '══════════════════════════════════════════════',
    `Generated:  ${new Date().toISOString()}`,
    `Session ID: ${session?.id ?? 'N/A'}`,
    `Started:    ${session ? formatDate(session.startedAt) : 'N/A'}`,
    `Events:     ${events.length}`,
    '',
    '──────────────────────────────────────────────',
    '  SUMMARY',
    '──────────────────────────────────────────────',
    `Total events:   ${events.length}`,
    `Safe:           ${events.filter((e) => e.severity === 'safe').length}`,
    `Warned:         ${events.filter((e) => e.severity === 'warn').length}`,
    `Flagged:        ${events.filter((e) => e.severity === 'flag').length}`,
    `Muted:          ${events.filter((e) => e.severity === 'mute').length}`,
    '',
    '──────────────────────────────────────────────',
    '  EVENTS',
    '──────────────────────────────────────────────',
    '',
  ];

  events.forEach((evt, idx) => {
    lines.push(
      `[${idx + 1}] ${formatTimestamp(evt.timestamp)}`,
      `  Action:    ${evt.action.toUpperCase()}  (${evt.severity})`,
      `  Emotion:   ${evt.emotion.emotion} (${Math.round(evt.emotion.confidence * 100)}%)`,
      `  Toxicity:  ${evt.toxicity.label.replace(/_/g, ' ')} (${Math.round(toxicityScore(evt.toxicity) * 100)}%)`,
      evt.transcript
        ? `  Transcript: "${evt.transcript}"`
        : '  Transcript: [audio only]',
      '',
    );
  });

  lines.push('══════════════════════════════════════════════');
  return lines.join('\n');
}

/**
 * Triggers a browser download for a string payload.
 */
function downloadFile(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/**
 * ExportButton
 *
 * Exports moderation event data as JSON (structured) or TXT (human-readable report).
 * Generates a timestamped filename and triggers a browser download.
 */
const ExportButton: React.FC<ExportButtonProps> = ({
  events,
  session,
  compact = false,
  className = '',
}) => {
  const [open, setOpen] = useState(false);
  const [justExported, setJustExported] = useState<ExportFormat | null>(null);

  const handleExport = (format: ExportFormat) => {
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
    const sessionId = session?.id ?? 'unknown';
    const filenameBase = `shield-report_${sessionId}_${timestamp}`;

    if (format === 'json') {
      const payload = {
        meta: {
          exportedAt: new Date().toISOString(),
          sessionId: session?.id,
          sessionStart: session?.startedAt,
          eventCount: events.length,
        },
        events,
      };
      downloadFile(JSON.stringify(payload, null, 2), `${filenameBase}.json`, 'application/json');
    } else {
      downloadFile(buildTextReport(events, session), `${filenameBase}.txt`, 'text/plain');
    }

    setJustExported(format);
    setOpen(false);
    setTimeout(() => setJustExported(null), 2000);
  };

  const isEmpty = events.length === 0;

  return (
    <div className={`relative ${className}`}>
      <button
        id="export-report-button"
        onClick={() => setOpen((v) => !v)}
        disabled={isEmpty}
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-label="Export moderation report"
        className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-sm font-medium transition-all disabled:cursor-not-allowed disabled:opacity-40 ${
          justExported
            ? 'border-emerald-500/30 bg-emerald-950/20 text-emerald-400'
            : 'border-white/10 bg-white/5 text-white/60 hover:border-white/20 hover:bg-white/8 hover:text-white'
        }`}
      >
        <Download className="h-4 w-4 shrink-0" aria-hidden="true" />
        {!compact && (
          <span>{justExported ? `Exported as .${justExported}!` : 'Export Report'}</span>
        )}
      </button>

      {/* Dropdown menu */}
      {open && (
        <>
          {/* Click-away overlay */}
          <div
            className="fixed inset-0 z-40"
            aria-hidden="true"
            onClick={() => setOpen(false)}
          />
          <div
            role="listbox"
            aria-label="Export format"
            className="absolute right-0 top-full z-50 mt-1.5 w-44 overflow-hidden rounded-xl border border-white/10 bg-[#0d0d0d] shadow-2xl shadow-black/50"
          >
            <button
              id="export-json-button"
              role="option"
              aria-selected={false}
              onClick={() => handleExport('json')}
              className="flex w-full items-center gap-3 px-4 py-3 text-sm text-white/60 transition hover:bg-white/5 hover:text-white"
            >
              <Code className="h-4 w-4 text-indigo-400" aria-hidden="true" />
              JSON (structured)
            </button>
            <button
              id="export-txt-button"
              role="option"
              aria-selected={false}
              onClick={() => handleExport('txt')}
              className="flex w-full items-center gap-3 border-t border-white/6 px-4 py-3 text-sm text-white/60 transition hover:bg-white/5 hover:text-white"
            >
              <FileText className="h-4 w-4 text-slate-400" aria-hidden="true" />
              Text report
            </button>
          </div>
        </>
      )}
    </div>
  );
};

export default ExportButton;
