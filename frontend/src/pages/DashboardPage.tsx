import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  Mic,
  MicOff,
  ShieldAlert,
} from 'lucide-react';
import { useModerationContext } from '../context/ModerationContext';
import { useSessionContext } from '../context/SessionContext';
import { useDemoContext } from '../context/DemoContext';
import { useAudioStreamContext } from '../context/AudioStreamContext';
import ModerationTimeline from '../components/ModerationTimeline';
import EmotionChart from '../components/EmotionChart';
import ToxicityChart from '../components/ToxicityChart';
import ToxicityCard from '../components/ToxicityCard';
import StatCard from '../components/StatCard';
import AlertBanner from '../components/AlertBanner';
import InputLevelMeter from '../components/InputLevelMeter';
import TranscriptViewer from '../components/TranscriptViewer';
import DecisionCard from '../components/DecisionCard';
import SystemStatus from '../components/SystemStatus';
import ExportButton from '../components/ExportButton';
import { NativeErrorBanner, NativeWarningBanner } from '../components/AudioSessionControls';
import type { ModerationEvent, EmotionChartPoint, ChartDataPoint } from '../types';
import { formatTimestamp, toxicityScore } from '../utils/formatters';

const MAX_CHART_POINTS = 30;

function buildEmotionChartPoint(event: ModerationEvent): EmotionChartPoint {
  const point: EmotionChartPoint = {
    time: formatTimestamp(event.timestamp),
    angry: null,
    fear: null,
    sad: null,
    happy: null,
    neutral: null,
    disgust: null,
    surprise: null,
    aggressive: null,
    non_aggressive: null,
  };
  if (event.emotion.emotion in point) point[event.emotion.emotion] = event.emotion.confidence;
  return point;
}

// ─── Tab types ────────────────────────────────────────────────────────────────

type DashboardTab = 'live' | 'transcript' | 'toxicity' | 'decision' | 'system';

const TABS: { id: DashboardTab; label: string }[] = [
  { id: 'live', label: 'Live Feed' },
  { id: 'transcript', label: 'Transcript' },
  { id: 'toxicity', label: 'Toxicity Details' },
  { id: 'decision', label: 'Last Decision' },
  { id: 'system', label: 'System Status' },
];

// ─── Page ─────────────────────────────────────────────────────────────────────

/** Generic explanation for events without an engine `reason` (demo scenarios). */
function fallbackReason(severity: ModerationEvent['severity']): string {
  switch (severity) {
    case 'mute':
      return 'High emotional intensity combined with high toxicity confidence triggered an automatic mute action.';
    case 'flag':
      return 'Emotionally charged speech with potentially harmful content was detected. Manual review recommended.';
    case 'warn':
      return 'Mildly elevated emotion or toxicity score detected. No immediate action required.';
    default:
      return 'Content passed all moderation thresholds. No action required.';
  }
}

const DashboardPage: React.FC = () => {
  const { events, stats, latestEvent } = useModerationContext();
  const { isDemoMode } = useDemoContext();
  const { activeSession, startSession, endSession, isLoading, error: sessionError } = useSessionContext();
  const {
    status: captureStatus,
    isStreaming,
    startStreaming,
    stopStreaming,
    error: audioError,
    nativeError,
    warning: audioWarning,
  } = useAudioStreamContext();

  const [dismissedAlerts, setDismissedAlerts] = useState<Set<string>>(new Set());
  const [activeTab, setActiveTab] = useState<DashboardTab>('live');
  const [highlightedEventId] = useState<string | undefined>();

  // Build chart data from recent events
  const emotionChartData = useMemo<EmotionChartPoint[]>(
    () =>
      [...events]
        .slice(0, MAX_CHART_POINTS)
        .reverse()
        .map(buildEmotionChartPoint),
    [events],
  );

  const toxicityChartData = useMemo<ChartDataPoint[]>(
    () =>
      [...events]
        .slice(0, MAX_CHART_POINTS)
        .reverse()
        .map((e) => ({
          time: formatTimestamp(e.timestamp),
          value: Math.round(toxicityScore(e.toxicity) * 100),
          label: e.toxicity.label,
        })),
    [events],
  );

  // High-severity alert to display
  const activeAlert =
    latestEvent &&
    (latestEvent.severity === 'mute' || latestEvent.severity === 'flag') &&
    !dismissedAlerts.has(latestEvent.id)
      ? latestEvent
      : null;

  const handleStartSession = async () => {
    if (!(await startSession())) return; // error shown below the header
    await startStreaming();
  };

  const handleEndSession = async () => {
    stopStreaming();
    if (activeSession) {
      await endSession(activeSession.id);
    }
  };

  return (
    <div className="flex flex-col gap-6 p-6">
      {/* ── Page Header ───────────────────────────────────────────────── */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Live Dashboard</h1>
          <p className="mt-0.5 text-sm text-white/60">
            Real-time voice moderation monitoring and AI pipeline explainability
          </p>
        </div>

        <div className="flex items-center gap-3">
          {/* Export */}
          <ExportButton events={events} session={activeSession} />

          {/* Session toggle (Demo Mode streams scripted events, no session) */}
          {isDemoMode ? null : activeSession ? (
            <button
              id="end-session-button"
              onClick={handleEndSession}
              disabled={isLoading}
              className="flex items-center gap-2 rounded-lg bg-red-600/20 px-4 py-2 text-sm font-medium text-red-300 ring-1 ring-red-500/30 transition-all hover:bg-red-600/30 disabled:opacity-50"
            >
              <MicOff className="h-4 w-4" />
              End Session
            </button>
          ) : (
            <button
              id="start-session-button"
              onClick={handleStartSession}
              disabled={isLoading}
              className="flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-lg shadow-indigo-500/20 transition-all hover:bg-indigo-500 disabled:opacity-50"
            >
              <Mic className="h-4 w-4" />
              Start Session
            </button>
          )}
        </div>
      </div>

      {/* ── Moderation Session Results Overview ────────────────────────── */}
      {activeSession && (
        <div className="grid grid-cols-2 gap-4 rounded-xl border border-white/8 bg-white/4 p-4 sm:grid-cols-4 lg:grid-cols-5 text-white/70 text-xs">
          <div>
            <span className="text-white/60 font-medium block">Session ID</span>
            <span className="font-mono text-white font-bold">{activeSession.id}</span>
          </div>
          <div>
            <span className="text-white/60 font-medium block">Status</span>
            {/* Session open ≠ audio flowing: report what the capture is doing. */}
            <span
              className={`inline-flex items-center gap-1 font-semibold ${
                isStreaming ? 'text-emerald-400' : 'text-amber-400'
              }`}
            >
              {isStreaming ? <CheckCircle2 className="h-3.5 w-3.5" /> : <AlertTriangle className="h-3.5 w-3.5" />}
              {isStreaming
                ? 'Live Streaming'
                : captureStatus === 'paused'
                  ? 'Paused — not moderating'
                  : 'Session open — capture stopped'}
            </span>
          </div>
          <div>
            <span className="text-white/60 font-medium block">Action Decision</span>
            <span className="font-semibold text-indigo-300 uppercase">
              {latestEvent?.actionTaken ?? latestEvent?.action ?? 'Monitoring'}
            </span>
          </div>
          <div>
            <span className="text-white/60 font-medium block">Processing Latency</span>
            <span className="font-mono text-white/80 flex items-center gap-1">
              <Clock className="h-3 w-3 text-indigo-400" />
              {latestEvent?.latencyMs != null ? `${Math.round(latestEvent.latencyMs)} ms` : '—'}
            </span>
          </div>
          <div className="col-span-2 sm:col-span-4 lg:col-span-1">
            <span className="text-white/60 font-medium block">Engine Protocol</span>
            <span className="font-mono text-white/60 flex items-center gap-1">
              <Cpu className="h-3 w-3 text-amber-400" />
              FastAPI + VAD + Whisper
            </span>
          </div>
        </div>
      )}

      {/* ── Alert Banner ──────────────────────────────────────────────── */}
      {activeAlert && (
        <AlertBanner
          event={activeAlert}
          onDismiss={() =>
            setDismissedAlerts((prev) => new Set([...prev, activeAlert.id]))
          }
        />
      )}

      {sessionError && (
        <div role="alert" className="rounded-xl border border-red-500/30 bg-red-950/40 px-4 py-3 text-sm text-red-300">
          {sessionError}
        </div>
      )}

      {/* ── Audio Error ───────────────────────────────────────────────── */}
      {nativeError ? (
        <NativeErrorBanner error={nativeError} />
      ) : audioError ? (
        <div role="alert" className="rounded-xl border border-red-500/30 bg-red-950/40 px-4 py-3 text-sm text-red-300">
          {audioError}
        </div>
      ) : audioWarning ? (
        <NativeWarningBanner warning={audioWarning} />
      ) : null}

      {/* ── Input level ───────────────────────────────────────────────── */}
      {activeSession && (
        <div className="rounded-xl border border-white/8 bg-white/3 p-4">
          <InputLevelMeter active={isStreaming || captureStatus === 'paused'} />
        </div>
      )}

      {/* ── Stats Row ─────────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatCard label="Total Events" value={stats.total} icon={Activity} iconColor="text-indigo-400" />
        <StatCard label="Safe" value={stats.safe} icon={CheckCircle2} iconColor="text-emerald-400" />
        <StatCard label="Warnings" value={stats.warned} icon={AlertTriangle} iconColor="text-amber-400" />
        <StatCard label="Flagged / Muted" value={stats.flagged + stats.muted} icon={ShieldAlert} iconColor="text-red-400" />
      </div>

      {/* ── Charts & Toxicity Analysis Row ───────────────────────────── */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <section
          aria-label="Emotion trends"
          className="rounded-xl border border-white/8 bg-white/3 p-5 lg:col-span-1"
        >
          <h2 className="mb-4 text-sm font-semibold text-white/70">Emotion per utterance</h2>
          <EmotionChart data={emotionChartData} />
        </section>

        <section
          aria-label="Toxicity trends"
          className="rounded-xl border border-white/8 bg-white/3 p-5 lg:col-span-1"
        >
          <h2 className="mb-4 text-sm font-semibold text-white/70">Toxicity Score</h2>
          <ToxicityChart data={toxicityChartData} />
        </section>

        <ToxicityCard
          toxicity={latestEvent?.toxicity}
          className="lg:col-span-1"
        />
      </div>

      {/* ── Tabbed Detail Panel ───────────────────────────────────────── */}
      <section aria-label="Moderation detail panels">
        {/* Tab bar */}
        <div
          role="tablist"
          aria-label="Dashboard detail tabs"
          className="mb-4 flex gap-1 rounded-xl border border-white/6 bg-white/3 p-1"
        >
          {TABS.map((tab) => (
            <button
              key={tab.id}
              id={`dashboard-tab-${tab.id}`}
              role="tab"
              aria-selected={activeTab === tab.id}
              aria-controls={`dashboard-panel-${tab.id}`}
              onClick={() => setActiveTab(tab.id)}
              className={`flex-1 rounded-lg px-3 py-2 text-sm font-medium transition-all ${
                activeTab === tab.id
                  ? 'bg-white/8 text-white'
                  : 'text-white/60 hover:text-white/60'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Tab panels */}
        <div id={`dashboard-panel-${activeTab}`} role="tabpanel">
          {activeTab === 'live' && (
            <div className="max-h-[600px] overflow-y-auto pr-1">
              <h2 className="mb-3 text-sm font-semibold text-white/70">
                Live Event Feed
                <span className="ml-2 text-xs font-normal text-white/60">
                  ({events.length} events)
                </span>
              </h2>
              <ModerationTimeline events={events} />
            </div>
          )}

          {activeTab === 'transcript' && (
            <TranscriptViewer
              events={events}
              highlightedId={highlightedEventId}
              className="max-h-[600px]"
            />
          )}

          {activeTab === 'toxicity' && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <ToxicityCard toxicity={latestEvent?.toxicity} />
              <div className="rounded-xl border border-white/8 bg-white/3 p-5">
                <h3 className="mb-3 text-sm font-semibold text-white/70">How the decision is made</h3>
                <p className="text-xs text-white/60 leading-relaxed">
                  The toxicity model labels each transcript toxic, offensive or safe. A fusion score
                  (0.4 × emotion + 0.6 × P(toxic)) then picks the action. Backend defaults
                  (decisions.md D4; set in backend/.env):
                </p>
                <div className="mt-4 space-y-2 text-xs">
                  <div className="flex justify-between border-b border-white/6 py-1.5">
                    <span className="text-white/60">Audio</span>
                    <span className="font-mono text-white/80">16 kHz mono, 0.5 s chunks</span>
                  </div>
                  <div className="flex justify-between border-b border-white/6 py-1.5">
                    <span className="text-white/60">Toxic / offensive label</span>
                    <span className="font-mono text-white/80">P(toxic) ≥ 0.70 / ≥ 0.50</span>
                  </div>
                  <div className="flex justify-between border-b border-white/6 py-1.5">
                    <span className="text-white/60">Mute / mask (toxic)</span>
                    <span className="font-mono text-white/80">fusion ≥ 0.70 / ≥ 0.55</span>
                  </div>
                </div>
              </div>
            </div>
          )}

          {activeTab === 'decision' && (
            latestEvent ? (
              <DecisionCard
                event={latestEvent}
                reason={latestEvent.reason ?? fallbackReason(latestEvent.severity)}
              />
            ) : (
              <div className="flex items-center justify-center rounded-xl border border-white/6 bg-white/2 py-12">
                <p className="text-sm text-white/50">No moderation events yet — start a session.</p>
              </div>
            )
          )}

          {activeTab === 'system' && (
            <SystemStatus />
          )}
        </div>
      </section>
    </div>
  );
};

export default DashboardPage;
