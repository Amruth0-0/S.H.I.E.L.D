import React from 'react';
import { Shield, ShieldAlert, ShieldOff } from 'lucide-react';
import OverlayToggle from '../OverlayToggle';
import { useModerationContext } from '../../context/ModerationContext';
import { useProtectionStatus } from '../../hooks/useProtectionStatus';
import { ACTION_TEXT_COLORS, toxicityScore } from '../../utils/formatters';
import type { ProtectionLevel } from '../../utils/protectionStatus';

const LEVEL_COLOR: Record<ProtectionLevel, string> = {
  protected: 'text-emerald-400',
  idle: 'text-white/80',
  warning: 'text-amber-300',
  off: 'text-red-300',
  demo: 'text-indigo-300',
};

/**
 * OverlayView
 *
 * What fits in the 380×260 always-on-top overlay: whether moderation is
 * running, the last action and the last three utterances. Replaces the
 * navbar and pages while overlay mode is on; capture keeps running
 * (AudioStreamProvider sits above the layout).
 */
const OverlayView: React.FC = () => {
  const status = useProtectionStatus();
  const { events, latestEvent } = useModerationContext();
  const Icon = status.level === 'off' ? ShieldOff : status.level === 'warning' ? ShieldAlert : Shield;

  return (
    <div className="flex h-screen flex-col gap-2 overflow-hidden bg-black p-3 text-white">
      <div className="flex items-center gap-2">
        <Icon className={`h-4 w-4 shrink-0 ${LEVEL_COLOR[status.level]}`} aria-hidden="true" />
        <p
          role="status"
          aria-live="polite"
          title={status.detail}
          className={`min-w-0 flex-1 truncate text-xs font-bold ${LEVEL_COLOR[status.level]}`}
        >
          {status.title}
        </p>
        <OverlayToggle />
      </div>

      <div className="flex items-baseline justify-between border-b border-white/10 pb-2">
        <span className="text-xs text-white/60">Last action</span>
        <span
          className={`text-2xl font-black uppercase ${
            latestEvent ? (ACTION_TEXT_COLORS[latestEvent.action] ?? 'text-white') : 'text-white/60'
          }`}
        >
          {latestEvent ? latestEvent.action : '—'}
        </span>
      </div>

      <ul aria-label="Last utterances" className="flex min-h-0 flex-1 flex-col gap-1.5 overflow-hidden">
        {events.length === 0 && <li className="text-xs text-white/50">Waiting for speech…</li>}
        {events.slice(0, 3).map((e) => (
          <li key={e.id} className="flex items-center gap-2 text-xs">
            <span className={`w-12 shrink-0 font-semibold uppercase ${ACTION_TEXT_COLORS[e.action] ?? 'text-white/70'}`}>
              {e.action}
            </span>
            <span className="min-w-0 flex-1 truncate text-white/80">{e.transcript || '[audio only]'}</span>
            <span className="shrink-0 tabular-nums text-white/60">{Math.round(toxicityScore(e.toxicity) * 100)}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
};

export default OverlayView;
