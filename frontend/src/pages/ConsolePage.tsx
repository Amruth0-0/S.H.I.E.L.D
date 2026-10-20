import React, { useEffect, useRef, useState } from 'react';
import { Send, Shield, ShieldAlert, ShieldOff, FlaskConical, Mic, MonitorSpeaker, RotateCw, Trash2 } from 'lucide-react';
import { useModerationContext } from '../context/ModerationContext';
import { useSessionContext } from '../context/SessionContext';
import { useDemoContext } from '../context/DemoContext';
import { useProcessingStatus } from '../hooks/useProcessingStatus';
import AudioSessionControls from '../components/AudioSessionControls';
import ProcessingPipeline from '../components/ProcessingPipeline';
import InputLevelMeter from '../components/InputLevelMeter';
import LiveTranscript from '../components/LiveTranscript';
import { useHealthCheck } from '../hooks/useHealthCheck';
import { useAudioStreamContext } from '../context/AudioStreamContext';
import { moderationApi } from '../services/api.service';
import { useProtectionStatus } from '../hooks/useProtectionStatus';
import { usePrefersReducedMotion } from '../hooks/usePrefersReducedMotion';
import type { ProtectionLevel } from '../utils/protectionStatus';
import type { ModerationEvent } from '../types';
import {
  formatTimestamp,
  SEVERITY_COLORS,
  ACTION_TEXT_COLORS,
  EMOTION_EMOJI,
  EMOTION_LABELS,
  toxicityScore,
} from '../utils/formatters';

// ─── Protection Status Banner ─────────────────────────────────────────────────

const LEVEL_STYLES: Record<ProtectionLevel, { bar: string; icon: string; title: string }> = {
  protected: { bar: 'border-emerald-500/20 bg-emerald-950/20', icon: 'bg-emerald-500/20 text-emerald-400', title: 'text-emerald-400' },
  idle: { bar: 'border-white/10 bg-white/3', icon: 'bg-white/10 text-white/60', title: 'text-white/80' },
  warning: { bar: 'border-amber-500/30 bg-amber-950/30', icon: 'bg-amber-500/20 text-amber-400', title: 'text-amber-300' },
  off: { bar: 'border-red-500/40 bg-red-950/50', icon: 'bg-red-500/20 text-red-400', title: 'text-red-300' },
  demo: { bar: 'border-indigo-500/20 bg-indigo-950/30', icon: 'bg-indigo-500/20 text-indigo-400', title: 'text-indigo-300' },
};

/**
 * Says whether speech is really being moderated right now (and if not, why),
 * next to the latest decision. Never "all good" by default.
 */
function ProtectionBanner({ event }: { event: ModerationEvent | null }) {
  const status = useProtectionStatus();
  const style = LEVEL_STYLES[status.level];
  const isHighRisk = event && (event.severity === 'flag' || event.severity === 'mute');
  const toxPct = event ? Math.round(toxicityScore(event.toxicity) * 100) : 0;
  const Icon = status.level === 'off' ? ShieldOff : status.level === 'warning' ? ShieldAlert : Shield;

  return (
    <div
      role="status"
      aria-live="polite"
      className={`flex items-center justify-between gap-4 border-b px-6 py-3 transition-colors duration-500 ${style.bar}`}
    >
      <div className="flex min-w-0 items-center gap-3">
        <div className={`flex h-7 w-7 shrink-0 items-center justify-center rounded ${style.icon}`}>
          <Icon className="h-4 w-4" aria-hidden="true" />
        </div>
        <div className="min-w-0">
          <p className={`text-base font-bold tracking-wide ${style.title}`}>{status.title}</p>
          <p className="text-xs text-white/60">{status.detail}</p>
        </div>
        {status.canRetry && (
          <button
            id="retry-connection-button"
            onClick={status.retry}
            className="ml-2 flex shrink-0 items-center gap-1.5 rounded-md border border-white/15 px-2.5 py-1 text-xs font-medium text-white/70 transition hover:border-white/30 hover:text-white"
          >
            <RotateCw className="h-3 w-3" aria-hidden="true" />
            Retry
          </button>
        )}
      </div>

      <div className="flex shrink-0 items-center gap-6 text-right">
        <div>
          <p className="text-xs font-medium tracking-widest text-white/50">TOXICITY</p>
          <p
            className={`text-xl font-black tabular-nums ${
              toxPct > 60 ? 'text-red-400' : toxPct > 30 ? 'text-amber-400' : 'text-emerald-400'
            }`}
          >
            {event ? `${toxPct}%` : '—'}
          </p>
        </div>
        <div>
          <p className="text-xs font-medium tracking-widest text-white/50">LAST ACTION</p>
          <p className={`text-xl font-black ${isHighRisk ? 'text-red-400' : 'text-emerald-400'}`}>
            {event ? event.action.toUpperCase() : '—'}
          </p>
        </div>
      </div>
    </div>
  );
}

// ─── Demo Mode Banner ─────────────────────────────────────────────────────────

function DemoBanner() {
  return (
    <div className="flex items-center gap-3 border-b border-indigo-500/20 bg-indigo-950/30 px-6 py-2">
      <FlaskConical className="h-3.5 w-3.5 shrink-0 text-indigo-400" aria-hidden="true" />
      <p className="text-xs text-indigo-300/80">
        <span className="font-semibold text-indigo-300">Demo Mode</span>
        {' '}— Simulated audio moderation session.
        A scripted voice-chat scenario plays through the full pipeline automatically.
        No backend or microphone required.
      </p>
    </div>
  );
}

// ─── Demo Active Source Indicator ────────────────────────────────────────────

function DemoActiveSource() {
  return (
    <div className="flex flex-col gap-3">
      {/* Dev mode notice card */}
      <div className="flex items-start gap-2 rounded-lg border border-indigo-500/20 bg-indigo-950/20 px-4 py-3">
        <FlaskConical className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" aria-hidden="true" />
        <div>
          <p className="text-xs font-semibold text-indigo-300">Demo Mode Active</p>
          <p className="mt-0.5 text-xs text-indigo-300/60">
            Audio is simulated. Events are generated automatically from a scripted
            gaming voice-chat scenario that escalates through allow, warn, mask and mute.
          </p>
        </div>
      </div>

      {/* Simulated source indicator */}
      <div className="flex items-center gap-2 rounded-lg border border-white/8 bg-white/3 px-3 py-2">
        <Mic className="h-4 w-4 text-indigo-400" />
        <span className="text-xs font-medium text-white/60">Microphone (simulated)</span>
        <span className="ml-auto h-2 w-2 rounded-full status-dot-live bg-indigo-400" aria-hidden="true" />
        <span className="text-xs text-white/50">Streaming</span>
      </div>

      {/* Simulated source indicator — system audio */}
      <div className="flex items-center gap-2 rounded-lg border border-white/8 bg-white/3 px-3 py-2 opacity-40">
        <MonitorSpeaker className="h-4 w-4 text-white/60" />
        <span className="text-xs font-medium text-white/60">System Audio (Tauri only)</span>
      </div>
    </div>
  );
}

// ─── Transcript Item ──────────────────────────────────────────────────────────

function TranscriptItem({ event }: { event: ModerationEvent }) {
  return (
    <div
      className={`border-l-2 py-3 pl-4 ${
        event.severity === 'mute'
          ? 'border-red-500'
          : event.severity === 'flag'
            ? 'border-orange-500'
            : event.severity === 'warn'
              ? 'border-amber-500'
              : 'border-white/10'
      }`}
    >
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <span
            role="img"
            aria-label={`Emotion: ${EMOTION_LABELS[event.emotion.emotion] ?? event.emotion.emotion}`}
            title={EMOTION_LABELS[event.emotion.emotion] ?? event.emotion.emotion}
            className="text-base"
          >
            {EMOTION_EMOJI[event.emotion.emotion] ?? '🎙️'}
          </span>
          {event.transcript && (
            <p className="text-sm text-white/80">"{event.transcript}"</p>
          )}
          {!event.transcript && (
            <p className="text-sm italic text-white/50">[audio only]</p>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-3 text-right text-xs">
          <span
            className={`font-semibold tabular-nums ${
              toxicityScore(event.toxicity) > 0.6
                ? 'text-red-400'
                : toxicityScore(event.toxicity) > 0.3
                  ? 'text-amber-400'
                  : 'text-emerald-400'
            }`}
          >
            {Math.round(toxicityScore(event.toxicity) * 100)}%
          </span>
          <span
            className={`rounded px-1.5 py-0.5 font-medium uppercase tracking-wider ${ACTION_TEXT_COLORS[event.action] ?? SEVERITY_COLORS[event.severity]}`}
          >
            {event.action}
          </span>
          <span className="text-white/50 tabular-nums">{formatTimestamp(event.timestamp)}</span>
        </div>
      </div>
    </div>
  );
}

// ─── Main Page ────────────────────────────────────────────────────────────────

const ConsolePage: React.FC = () => {
  const { events, latestEvent, addEvents, clearEvents, transcript, clearTranscript } = useModerationContext();
  const { engineConfig } = useHealthCheck();
  const [feedTab, setFeedTab] = useState<'transcript' | 'decisions'>('transcript');
  const { activeSession, startSession, endSession, error: sessionError } = useSessionContext();
  const { isDemoMode, demoSessionId } = useDemoContext();
  const capture = useAudioStreamContext();
  const { currentStage, elapsedMs } = useProcessingStatus(
    isDemoMode ? (demoSessionId ?? undefined) : activeSession?.id,
  );

  const [manualText, setManualText] = useState('');
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const feedRef = useRef<HTMLDivElement>(null);
  const reducedMotion = usePrefersReducedMotion();

  // Keep the newest utterance in view. Scrolls the feed only (scrollIntoView
  // also scrolled the page around it).
  useEffect(() => {
    const feed = feedRef.current;
    feed?.scrollTo({ top: feed.scrollHeight, behavior: reducedMotion ? 'auto' : 'smooth' });
  }, [events, reducedMotion]);

  const handleSessionStart = async (): Promise<boolean> => {
    if (isDemoMode || activeSession) return true;
    return startSession();
  };

  const handleSessionStop = async () => {
    if (!isDemoMode && activeSession) await endSession(activeSession.id);
  };

  const handleAnalyzeText = async () => {
    const text = manualText.trim();
    if (!text) return;

    if (!activeSession) {
      setAnalyzeError('Start a session before submitting text for analysis.');
      return;
    }

    setIsAnalyzing(true);
    setAnalyzeError(null);

    const result = await moderationApi.analyzeText(activeSession.id, text);

    setIsAnalyzing(false);

    if (result.success) {
      setManualText('');
      addEvents(result.data.events ?? []);
    } else {
      setAnalyzeError(result.error.message);
    }
  };

  const sessionLabel = isDemoMode
    ? `● demo — ${demoSessionId?.slice(0, 8) ?? 'running'}`
    : activeSession
      ? `● active — ${activeSession.id.slice(0, 8)}`
      : '○ no active session';

  return (
    <div className="flex flex-col">
      {/* Demo mode banner */}
      {isDemoMode && <DemoBanner />}

      {/* Risk Banner */}
      <ProtectionBanner event={latestEvent} />

      {/* Two-column layout */}
      <div className="grid h-[calc(100vh-7rem)] grid-cols-[420px_1fr] divide-x divide-white/6">
        {/* Left — Controls */}
        <div className="flex flex-col gap-0 overflow-y-auto">

          {/* Live Capture Panel */}
          <div className="border-b border-white/6 px-5 py-4">
            <div className="mb-3 flex items-center justify-between">
              <p className="text-xs font-medium tracking-widest text-white/60">LIVE CAPTURE</p>
              <span className="text-xs text-white/50">{sessionLabel}</span>
            </div>

            {/* Real input level (demo: a labelled simulation, there is no audio) */}
            <div className="mb-3 rounded-lg border border-white/6 bg-white/3 px-3 py-2.5">
              {isDemoMode ? (
                <div className="flex h-8 items-end justify-center gap-0.5" aria-label="Simulated audio" role="img">
                  {Array.from({ length: 28 }).map((_, i) => (
                    <div
                      key={i}
                      className="waveform-bar w-1 rounded-sm bg-indigo-500/70"
                      style={{
                        height: `${20 + Math.sin(i * 0.8) * 40}%`,
                        animationDuration: `${0.4 + (i % 5) * 0.1}s`,
                        animationDelay: `${(i % 7) * 0.05}s`,
                      }}
                    />
                  ))}
                </div>
              ) : (
                <InputLevelMeter active={capture.status === 'streaming' || capture.status === 'paused'} />
              )}
            </div>

            {/* In demo mode: show the simulated-source indicator instead of real controls */}
            {isDemoMode ? (
              <DemoActiveSource />
            ) : (
              /* AudioSessionControls — source selection + start/pause/stop */
              <AudioSessionControls
                onSessionStart={handleSessionStart}
                onSessionStop={handleSessionStop}
              />
            )}
            {!isDemoMode && sessionError && (
              <p role="alert" className="mt-2 text-xs text-red-400">{sessionError}</p>
            )}
          </div>

          {/* Processing Pipeline Strip */}
          <div className="border-b border-white/6 px-5 py-3">
            <p className="mb-2 text-xs font-medium tracking-widest text-white/50">PIPELINE</p>
            <div>
              <ProcessingPipeline
                currentStage={currentStage}
                elapsedMs={elapsedMs}
                compact
              />
            </div>
          </div>

          {/* Manual Text Input Panel */}
          <div className="px-5 py-4">
            <label htmlFor="manual-text-input" className="mb-3 block text-xs font-medium tracking-widest text-white/60">
              MANUAL TEST INPUT
            </label>
            <textarea
              id="manual-text-input"
              disabled={isDemoMode}
              aria-describedby="manual-text-hint"
              value={manualText}
              onChange={(e) => setManualText(e.target.value)}
              placeholder="Type an utterance to test moderation…"
              rows={4}
              className="w-full resize-none rounded-lg border border-white/8 bg-white/4 px-3 py-2.5 text-sm text-white/80 placeholder:text-white/50 focus:border-indigo-500/50 focus:outline-none focus:ring-1 focus:ring-indigo-500/30"
              onKeyDown={(e) => {
                if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) void handleAnalyzeText();
              }}
            />
            {analyzeError && (
              <p role="alert" className="mt-1.5 text-xs text-red-400">{analyzeError}</p>
            )}
            <p id="manual-text-hint" className="mt-1.5 text-xs text-white/50">
              {isDemoMode
                ? 'Text analysis uses the real models, so it is off in Demo Mode.'
                : !activeSession
                  ? 'Start a session to test text.'
                  : 'Ctrl+Enter to analyze.'}
            </p>
            <button
              id="analyze-text-button"
              onClick={() => void handleAnalyzeText()}
              disabled={isDemoMode || !activeSession || !manualText.trim() || isAnalyzing}
              className="mt-2 flex w-full items-center justify-center gap-2 rounded-md border border-white/10 py-2 text-xs font-medium text-white/60 transition hover:border-white/20 hover:text-white/70 disabled:cursor-not-allowed disabled:opacity-30"
            >
              <Send className={`h-3.5 w-3.5 ${isAnalyzing ? 'animate-pulse' : ''}`} />
              {isAnalyzing ? 'Analyzing…' : 'Analyze Text'}
            </button>
          </div>
        </div>

        {/* Right — Transcript Feed */}
        <div className="flex flex-col overflow-hidden">
          <div className="flex items-center justify-between border-b border-white/6 px-5 py-2">
            <div role="tablist" aria-label="Console feed" className="flex items-center gap-1">
              {([
                ['transcript', 'LIVE TRANSCRIPT'],
                ['decisions', 'DECISIONS'],
              ] as const).map(([tab, label]) => (
                <button
                  key={tab}
                  id={`feed-tab-${tab}`}
                  type="button"
                  role="tab"
                  aria-selected={feedTab === tab}
                  aria-controls={`feed-panel-${tab}`}
                  onClick={() => setFeedTab(tab)}
                  className={`rounded px-2 py-1 text-xs font-medium tracking-widest transition-colors ${
                    feedTab === tab ? 'bg-white/8 text-white/80' : 'text-white/50 hover:text-white/70'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-3">
              <span className="text-xs text-white/50">
                {feedTab === 'transcript' ? `${transcript.length} lines` : `${events.length} decisions`}
              </span>
              {/* Clears the on-screen feed only; decisions stay in Sessions / History. */}
              <button
                type="button"
                onClick={feedTab === 'transcript' ? clearTranscript : clearEvents}
                disabled={(feedTab === 'transcript' ? transcript.length : events.length) === 0}
                title="Clear the feed (saved sessions are kept)"
                className="flex items-center gap-1 rounded px-1.5 py-0.5 text-xs text-white/60 transition-colors hover:bg-white/6 hover:text-white/70 disabled:pointer-events-none disabled:opacity-30"
              >
                <Trash2 className="h-3 w-3" />
                Clear
              </button>
            </div>
          </div>

          {feedTab === 'transcript' && (
            <div id="feed-panel-transcript" role="tabpanel" aria-labelledby="feed-tab-transcript" className="flex min-h-0 flex-1 flex-col">
              <LiveTranscript
                lines={transcript}
                className="min-h-0 flex-1 px-5 py-3"
                emptyHint={
                  isDemoMode
                    ? 'The demo script sends a line for every utterance.'
                    : engineConfig?.transcribeAll === false
                      ? 'Calm speech is transcribed only while the backend is idle. Set PIPELINE_TRANSCRIBE_ALL=true in backend/.env to see every utterance.'
                      : 'Every utterance you say appears here; flagged ones are highlighted.'
                }
              />
              {!isDemoMode && engineConfig?.transcribeAll === false && transcript.length > 0 && (
                <p className="border-t border-white/6 px-5 py-2 text-xs text-white/50">
                  Some calm sentences may be missing: live transcript mode is off (PIPELINE_TRANSCRIBE_ALL).
                </p>
              )}
            </div>
          )}

          <div
            ref={feedRef}
            id="feed-panel-decisions"
            role="tabpanel"
            aria-labelledby="feed-tab-decisions"
            hidden={feedTab !== 'decisions'}
            className="flex-1 overflow-y-auto px-5 py-3"
          >
            {events.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
                <Shield className="h-8 w-8 text-white/50" />
                {isDemoMode ? (
                  <div className="flex flex-col items-center gap-1">
                    <p className="text-sm text-white/50">Demo is starting…</p>
                    <p className="text-xs text-white/50">
                      First utterance arrives in ~1 second
                    </p>
                  </div>
                ) : (
                  <p className="text-sm text-white/50">Awaiting speech input…</p>
                )}
              </div>
            ) : (
              <div
                role="log"
                aria-live="polite"
                aria-relevant="additions"
                aria-label="Moderated utterances, newest last"
                className="flex flex-col-reverse gap-0.5"
              >
                {events.map((event) => (
                  <TranscriptItem key={event.id} event={event} />
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default ConsolePage;
