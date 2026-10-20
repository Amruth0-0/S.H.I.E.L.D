import React, { useEffect, useState } from 'react';
import {
  Save, CheckCircle, Server, Wifi, Brain,
  RefreshCw, FlaskConical, ChevronRight, AlertTriangle,
  Clock, ShieldAlert, Mic,
} from 'lucide-react';
import { useSystemStatus } from '../hooks/useSystemStatus';
import { useHealthCheck } from '../hooks/useHealthCheck';
import MicCalibration from '../components/MicCalibration';
import { decisionRules } from '../utils/decisionRules';
import { useDemoContext } from '../context/DemoContext';
import { useNavigate } from 'react-router-dom';
import type { SystemServiceState } from '../types';
import {
  applyPlaybackConfig,
  loadPlaybackPrefs,
  savePlaybackPrefs,
  type PlaybackPrefs,
  type SubstitutionMode,
  loadOutputDevice,
  saveOutputDevice,
} from '../services/playbackConfig';
import { isTauri, nativeAudioBridge } from '../services/nativeAudioBridge';
import { detectPlatform, virtualDeviceSetup } from '../services/audioDeviceGuidance';

// Settings that no longer exist; removed from storage once.
const STALE_KEYS = ['shield_thresholds', 'shield_prefer_system_audio', 'shield_auto_start'];

// ─── Section Wrapper ──────────────────────────────────────────────────────────

function Section({
  title,
  subtitle,
  icon,
  children,
}: {
  title: string;
  subtitle?: string;
  icon: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-xl border border-white/8 bg-white/[0.02]">
      <div className="flex items-center gap-3 border-b border-white/6 px-6 py-4">
        <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-white/5 text-white/60">
          {icon}
        </div>
        <div>
          <p className="text-sm font-semibold text-white/80">{title}</p>
          {subtitle && (
            <p className="text-xs text-white/50">{subtitle}</p>
          )}
        </div>
      </div>
      <div className="p-6">{children}</div>
    </div>
  );
}

// ─── Service Status Row ───────────────────────────────────────────────────────

const STATUS_DOT: Record<string, string> = {
  online:  'bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.5)]',
  offline: 'bg-red-500',
  degraded:'bg-amber-400',
  loading: 'bg-white/30 animate-pulse',
};

const STATUS_LABEL: Record<string, string> = {
  online:  'Online',
  offline: 'Offline',
  degraded:'Degraded',
  loading: 'Checking…',
};

function ServiceRow({ service }: { service: SystemServiceState }) {
  return (
    <div className="flex items-center justify-between py-2.5">
      <div className="flex items-center gap-3">
        <span
          className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT[service.status] ?? 'bg-white/20'}`}
          aria-hidden="true"
        />
        <div>
          <p className="text-sm font-medium text-white/70">{service.label}</p>
          {service.detail && (
            <p className="text-xs text-white/50">{service.detail}</p>
          )}
        </div>
      </div>
      <div className="flex items-center gap-3 text-right">
        {service.latencyMs != null && (
          <span className="text-xs tabular-nums text-white/50">{service.latencyMs}ms</span>
        )}
        <span
          className={`text-xs font-semibold ${
            service.status === 'online'
              ? 'text-emerald-400'
              : service.status === 'offline'
                ? 'text-red-400'
                : service.status === 'degraded'
                  ? 'text-amber-400'
                  : 'text-white/50'
          }`}
        >
          {STATUS_LABEL[service.status] ?? service.status}
        </span>
      </div>
    </div>
  );
}

// ─── Connection Config Row ────────────────────────────────────────────────────

function ConfigRow({ label, value, id }: { label: string; value: string; id: string }) {
  return (
    <div className="flex items-center justify-between py-2.5">
      <p className="text-sm text-white/50">{label}</p>
      <code
        id={id}
        className="rounded border border-white/8 bg-white/4 px-3 py-1 font-mono text-xs text-indigo-300"
      >
        {value}
      </code>
    </div>
  );
}

// ─── Toggle Switch ────────────────────────────────────────────────────────────

function Toggle({
  enabled,
  onChange,
  id,
}: {
  enabled: boolean;
  onChange: (v: boolean) => void;
  id: string;
}) {
  return (
    <button
      id={id}
      role="switch"
      aria-checked={enabled}
      onClick={() => onChange(!enabled)}
      className={`relative h-5 w-9 rounded-full transition-colors ${
        enabled ? 'bg-indigo-600' : 'bg-white/15'
      }`}
    >
      <span
        className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform ${
          enabled ? 'translate-x-4' : 'translate-x-0.5'
        }`}
      />
    </button>
  );
}

// ─── Page ─────────────────────────────────────────────────────────────────────

const SettingsPage: React.FC = () => {
  const navigate = useNavigate();
  const { services, refresh, anyOffline } = useSystemStatus();
  const { engineConfig } = useHealthCheck();
  const rules = decisionRules(engineConfig);
  const { isDemoMode, startDemo, stopDemo } = useDemoContext();

  const handleStopDemo = () => {
    stopDemo();
    navigate('/');
  };

  useEffect(() => {
    try {
      STALE_KEYS.forEach((k) => localStorage.removeItem(k));
    } catch {
      // storage blocked: nothing to clean
    }
  }, []);

  // ── Delay Buffer & Live Intercept ───────────────────────────────────────────
  const [delaySeconds, setDelaySeconds] = useState<number>(() => loadPlaybackPrefs().delaySeconds);
  const [interceptMode, setInterceptMode] = useState<SubstitutionMode>(
    () => loadPlaybackPrefs().substitutionMode,
  );
  const [enableInterceptBuffer, setEnableInterceptBuffer] = useState<boolean>(
    () => loadPlaybackPrefs().interceptEnabled,
  );
  const [delaySaved, setDelaySaved] = useState(false);
  const [delayError, setDelayError] = useState<string | null>(null);
  // Where intercepted audio plays ('' = system default output).
  const [outputDevice, setOutputDevice] = useState<string>(() => loadOutputDevice());
  const [outputDevices, setOutputDevices] = useState<string[]>([]);
  const platform = detectPlatform();

  useEffect(() => {
    let cancelled = false;
    void nativeAudioBridge.getOutputDevices().then((names) => {
      if (!cancelled) setOutputDevices(names);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const saveDelayPrefs = async () => {
    const prefs: PlaybackPrefs = {
      delaySeconds,
      interceptEnabled: enableInterceptBuffer,
      substitutionMode: interceptMode,
    };
    savePlaybackPrefs(prefs);
    saveOutputDevice(outputDevice);
    try {
      // Applies live in the native shell; outside Tauri it is applied the
      // next time capture starts in the desktop app.
      await applyPlaybackConfig(prefs);
      setDelayError(null);
      setDelaySaved(true);
      setTimeout(() => setDelaySaved(false), 2000);
    } catch (err) {
      setDelayError(String(err));
    }
  };

  // ── Connection env ──────────────────────────────────────────────────────────
  const apiUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000';
  const wsUrl = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000/ws';

  return (
    <div className="flex flex-col gap-0">
      {/* Header */}
      <div className="border-b border-white/6 px-8 py-5">
        <h1 className="text-2xl font-black text-white">Settings</h1>
        <p className="mt-0.5 text-xs font-medium tracking-widest text-white/50">
          MODERATION ENGINE · AUDIO · CONNECTIONS · SYSTEM STATUS
        </p>
      </div>

      <div className="mx-auto w-full max-w-3xl px-8 py-6 flex flex-col gap-6">

        {/* ── Demo Mode ────────────────────────────────────────────────────── */}
        <Section
          icon={<FlaskConical className="h-4 w-4" />}
          title="Demo Mode"
          subtitle="Simulate the full moderation pipeline without a backend or microphone"
        >
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-white/70">
                {isDemoMode ? 'Demo is currently running' : 'Demo is inactive'}
              </p>
              <p className="mt-0.5 text-xs text-white/50">
                {isDemoMode
                  ? '18-utterance scripted scenario playing through the pipeline every ~2.8s'
                  : 'Activates a scripted voice-chat session with automatic pipeline animation'}
              </p>
            </div>
            {isDemoMode ? (
              <div className="flex items-center gap-2">
                <button
                  id="settings-go-to-console-button"
                  onClick={() => navigate('/console')}
                  className="flex items-center gap-1.5 rounded-md border border-indigo-500/30 bg-indigo-500/10 px-3 py-1.5 text-xs font-semibold text-indigo-400 transition hover:bg-indigo-500/20"
                >
                  View Console <ChevronRight className="h-3 w-3" />
                </button>
                <button
                  id="settings-stop-demo-button"
                  onClick={handleStopDemo}
                  className="flex items-center gap-1.5 rounded-md border border-red-500/25 bg-red-950/20 px-3 py-1.5 text-xs font-semibold text-red-400 transition hover:bg-red-950/40"
                >
                  Stop Demo
                </button>
              </div>
            ) : (
              <button
                id="settings-start-demo-button"
                onClick={() => { startDemo(); navigate('/console'); }}
                className="flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-500"
              >
                <FlaskConical className="h-4 w-4" />
                Launch Demo
              </button>
            )}
          </div>

          {isDemoMode && (
            <div className="mt-4 flex items-center gap-2 rounded-lg border border-indigo-500/15 bg-indigo-950/20 px-4 py-2.5">
              <span className="h-1.5 w-1.5 rounded-full bg-indigo-400 status-dot-live" />
              <p className="text-xs text-indigo-300/70">
                Demo session active — navigate to any page to see live data
              </p>
            </div>
          )}
        </Section>

        {/* ── System Status ─────────────────────────────────────────────────── */}
        <Section
          icon={<Server className="h-4 w-4" />}
          title="System Status"
          subtitle="Live health of all S.H.I.E.L.D. services"
        >
          {anyOffline && !isDemoMode && (
            <div className="mb-4 flex items-center gap-2 rounded-lg border border-amber-500/20 bg-amber-950/20 px-4 py-2.5">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
              <p className="text-xs text-amber-300">
                One or more services are offline. Start the FastAPI backend (see backend/README.md) and
                check that its models are fetched (scripts/fetch_models.sh).
              </p>
            </div>
          )}

          <div className="divide-y divide-white/4">
            {services.map((s) => (
              <ServiceRow key={s.name} service={s} />
            ))}
          </div>

          <button
            id="refresh-system-status-button"
            onClick={refresh}
            className="mt-4 flex items-center gap-1.5 rounded-md border border-white/10 px-3 py-1.5 text-xs text-white/60 transition hover:border-white/20 hover:text-white/70"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh Status
          </button>
        </Section>

        {/* ── Connection Config ─────────────────────────────────────────────── */}
        <Section
          icon={<Wifi className="h-4 w-4" />}
          title="Connection"
          subtitle="Backend endpoints loaded from .env at build time"
        >
          <div className="divide-y divide-white/4">
            <ConfigRow label="REST API" value={apiUrl} id="config-api-url" />
            <ConfigRow label="WebSocket" value={wsUrl} id="config-ws-url" />
            <ConfigRow
              label="Mock Mode"
              value={import.meta.env.VITE_USE_MOCK_WS === 'true' ? 'Enabled' : 'Disabled'}
              id="config-mock-ws"
            />
          </div>
          <p className="mt-4 text-xs text-white/50">
            To change these values, edit <code className="text-white/60">frontend/.env</code> and restart the dev server.
          </p>
        </Section>

        {/* ── Audio Capture ─────────────────────────────────────────────────── */}
        <Section
          icon={<Mic className="h-4 w-4" />}
          title="Audio Capture"
          subtitle="Check that the backend can hear your microphone"
        >
          <MicCalibration />
        </Section>

        {/* ── Live Intercept & Delay Buffer ─────────────────────────────────── */}
        <Section
          icon={<Clock className="h-4 w-4" />}
          title="Live Audio Intercept & Delay Buffer"
          subtitle="Audio plays this many seconds late, so flagged speech is censored before anyone hears it"
        >
          <div className="divide-y divide-white/4">
            {/* Enable Intercept Buffer */}
            <div className="flex items-center justify-between py-3">
              <div className="flex items-start gap-3">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" />
                <div>
                  <p className="text-sm font-medium text-white/70">Enable Intercept Buffer</p>
                  <p className="text-xs text-white/50">
                    Hold audio back for the delay below so flagged speech can be replaced before it plays. Off = no censoring.
                  </p>
                </div>
              </div>
              <Toggle
                id="toggle-enable-intercept"
                enabled={enableInterceptBuffer}
                onChange={setEnableInterceptBuffer}
              />
            </div>

            {/* Delay Window Duration */}
            <div className="flex items-center gap-6 py-4">
              <div className="w-44 shrink-0">
                <p className="text-sm font-bold text-indigo-300">Delay Window</p>
                <p className="text-xs text-white/50">Pipeline latency buffer (seconds)</p>
              </div>
              <div className="relative flex-1">
                <input
                  type="range"
                  min={0.5}
                  max={5.0}
                  step={0.25}
                  value={delaySeconds}
                  onChange={(e) => setDelaySeconds(parseFloat(e.target.value))}
                  id="slider-delay-seconds"
                  className="w-full cursor-pointer accent-indigo-500"
                />
              </div>
              <div className="w-16 shrink-0 rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-2 py-1 text-center font-mono text-sm font-bold text-indigo-300">
                {delaySeconds.toFixed(2)}s
              </div>
            </div>

            {/* Substitution Mode */}
            <div className="flex items-center justify-between py-3">
              <div>
                <p className="text-sm font-medium text-white/70">Flagged Segment Action</p>
                <p className="text-xs text-white/50">
                  What masked segments are replaced with before playback (muted segments are always silenced)
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  id="btn-intercept-silence"
                  onClick={() => setInterceptMode('silence')}
                  className={`rounded px-3 py-1 text-xs font-semibold transition ${
                    interceptMode === 'silence'
                      ? 'bg-indigo-600 text-white'
                      : 'border border-white/10 bg-white/5 text-white/60 hover:text-white'
                  }`}
                >
                  Silence
                </button>
                <button
                  id="btn-intercept-beep"
                  onClick={() => setInterceptMode('beep')}
                  className={`rounded px-3 py-1 text-xs font-semibold transition ${
                    interceptMode === 'beep'
                      ? 'bg-amber-600 text-white'
                      : 'border border-white/10 bg-white/5 text-white/60 hover:text-white'
                  }`}
                >
                  1000Hz Beep
                </button>
              </div>
            </div>
          </div>

          {/* Output device for intercepted playback */}
          <div className="flex items-center justify-between gap-4 border-t border-white/4 py-3">
            <div>
              <p className="text-sm font-medium text-white/70">Intercepted Audio Output</p>
              <p className="text-xs text-white/50">
                Where censored audio plays. Applies when capture next starts.
              </p>
              <p className="mt-1 text-xs text-white/60" id="output-device-setup-hint">
                {platform === 'linux'
                  ? 'Linux lists only ALSA devices here; leave "System default" and route with ' +
                    'scripts/setup_virtual_sink.sh (up, then speak or listen) while capture runs.'
                  : virtualDeviceSetup(platform)}
              </p>
              {!isTauri() && (
                <p className="mt-1 text-xs text-white/50">
                  Output devices are listed in the desktop app only.
                </p>
              )}
            </div>
            <select
              id="select-output-device"
              value={outputDevice}
              onChange={(e) => setOutputDevice(e.target.value)}
              className="max-w-56 shrink-0 rounded-md border border-white/10 bg-white/5 px-2 py-1 text-xs text-white/70"
            >
              <option value="">System default</option>
              {outputDevice && !outputDevices.includes(outputDevice) && (
                <option value={outputDevice}>{outputDevice} (not found)</option>
              )}
              {outputDevices.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>

          <button
            id="save-delay-prefs-button"
            onClick={() => void saveDelayPrefs()}
            className={`mt-4 flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition ${
              delaySaved
                ? 'bg-emerald-600 text-white'
                : 'border border-white/10 bg-indigo-600/80 text-white hover:bg-indigo-600'
            }`}
          >
            {delaySaved ? <CheckCircle className="h-3.5 w-3.5" /> : <Save className="h-3.5 w-3.5" />}
            {delaySaved ? 'Delay Preferences Saved!' : 'Save Delay Preferences'}
          </button>
          {delayError && (
            <p className="mt-2 text-xs text-red-400" role="alert">
              Native shell rejected the settings: {delayError}
            </p>
          )}
        </Section>

        {/* ── Decision Rules (read-only) ─────────────────────────────────── */}
        <Section
          icon={<Brain className="h-4 w-4" />}
          title="Decision Rules"
          subtitle="How the backend picks an action; set on the server, not here"
        >
          <p className="mb-3 text-xs text-white/60">
            Fusion = 0.4 × emotion + 0.6 × P(toxic).{' '}
            {engineConfig
              ? 'Values reported by the running backend.'
              : 'Defaults shown: this backend does not report its settings.'}{' '}
            Change them in <code className="text-white/70">backend/.env</code> (PIPELINE_TOXICITY_THRESHOLD,
            PIPELINE_FUSION_MUTE_THRESHOLD, …) and restart the backend.
          </p>
          {engineConfig && (engineConfig.toxicityModel || engineConfig.asrFallback) && (
            <div className="mb-3 flex gap-6 text-xs">
              {engineConfig.toxicityModel && (
                <p>
                  <span className="text-white/50">Toxicity model </span>
                  <span className="font-mono text-white/80">{engineConfig.toxicityModel}</span>
                </p>
              )}
              {engineConfig.asrFallback && (
                <p>
                  <span className="text-white/50">Calm-speech transcription </span>
                  <span className="font-mono text-white/80">{engineConfig.asrFallback}</span>
                </p>
              )}
              {engineConfig.transcribeAll !== undefined && (
                <p>
                  <span className="text-white/50">Live transcript (every utterance) </span>
                  <span className="font-mono text-white/80">{engineConfig.transcribeAll ? 'on' : 'off'}</span>
                </p>
              )}
              {engineConfig.partialAsr && (
                <p>
                  <span className="text-white/50">Early decisions (partial transcripts) </span>
                  <span className="font-mono text-white/80">{engineConfig.partialAsr}</span>
                </p>
              )}
            </div>
          )}
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="text-white/50">
                <th className="pb-2 font-medium">Transcript</th>
                <th className="pb-2 font-medium">When</th>
                <th className="pb-2 text-right font-medium">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {rules.map((r) => (
                <tr key={`${r.label}-${r.action}-${r.when}`}>
                  <td className="py-1.5 text-white/80">{r.label}</td>
                  <td className="py-1.5 font-mono text-white/60">{r.when}</td>
                  <td className={`py-1.5 text-right font-bold ${r.color}`}>{r.action}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Section>

      </div>
    </div>
  );
};

export default SettingsPage;
