import React, { useEffect, useState } from 'react';
import {
  Save, CheckCircle, Server, Wifi, Brain, Mic,
  RefreshCw, FlaskConical, ChevronRight, AlertTriangle,
  MonitorSpeaker, Settings2, Clock, ShieldAlert,
} from 'lucide-react';
import { useSystemStatus } from '../hooks/useSystemStatus';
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

// ─── Threshold Types ──────────────────────────────────────────────────────────

interface Thresholds {
  warn: number;
  mute: number;
  block: number;
}

const STORAGE_KEY = 'shield_thresholds';
const DEFAULTS: Thresholds = { warn: 35, mute: 60, block: 80 };

const BANDS: {
  key: keyof Thresholds;
  label: string;
  sublabel: string;
  color: string;
  textColor: string;
}[] = [
  {
    key: 'warn',
    label: 'Warn',
    sublabel: 'Issue a warning to the user',
    color: '#fbbf24',
    textColor: 'text-amber-400',
  },
  {
    key: 'mute',
    label: 'Mute',
    sublabel: 'Suppress audio output',
    color: '#f97316',
    textColor: 'text-orange-400',
  },
  {
    key: 'block',
    label: 'Block',
    sublabel: 'Block and log the utterance',
    color: '#ef4444',
    textColor: 'text-red-400',
  },
];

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
        <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-white/5 text-white/40">
          {icon}
        </div>
        <div>
          <p className="text-sm font-semibold text-white/80">{title}</p>
          {subtitle && (
            <p className="text-xs text-white/30">{subtitle}</p>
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
            <p className="text-xs text-white/25">{service.detail}</p>
          )}
        </div>
      </div>
      <div className="flex items-center gap-3 text-right">
        {service.latencyMs != null && (
          <span className="text-xs tabular-nums text-white/25">{service.latencyMs}ms</span>
        )}
        <span
          className={`text-xs font-semibold ${
            service.status === 'online'
              ? 'text-emerald-400'
              : service.status === 'offline'
                ? 'text-red-400'
                : service.status === 'degraded'
                  ? 'text-amber-400'
                  : 'text-white/30'
          }`}
        >
          {STATUS_LABEL[service.status] ?? service.status}
        </span>
      </div>
    </div>
  );
}

// ─── Threshold Slider ─────────────────────────────────────────────────────────

function SliderRow({
  label,
  sublabel,
  value,
  min,
  max,
  color,
  textColor,
  onChange,
}: {
  label: string;
  sublabel: string;
  value: number;
  min: number;
  max: number;
  color: string;
  textColor: string;
  onChange: (val: number) => void;
}) {
  const pct = ((value - min) / (max - min)) * 100;

  return (
    <div className="flex items-center gap-6 py-4">
      {/* Label */}
      <div className="w-36 shrink-0">
        <p className={`text-sm font-bold ${textColor}`}>{label}</p>
        <p className="text-xs text-white/25">{sublabel}</p>
      </div>

      {/* Slider track */}
      <div className="relative flex-1">
        <div className="h-1 w-full rounded-full bg-white/10" />
        <div
          className="absolute top-0 h-1 rounded-full transition-all"
          style={{ width: `${pct}%`, background: color }}
        />
        <input
          type="range"
          min={min}
          max={max}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          aria-label={`${label} threshold`}
          className="absolute inset-0 h-1 w-full cursor-pointer opacity-0"
          style={{ zIndex: 10 }}
        />
        {/* Custom thumb */}
        <div
          className="absolute top-1/2 h-4 w-4 -translate-y-1/2 rounded-full ring-2 ring-black transition-all"
          style={{
            left: `calc(${pct}% - 8px)`,
            background: color,
            boxShadow: `0 0 10px ${color}60`,
          }}
        />
      </div>

      {/* Value badge */}
      <div
        className={`w-14 shrink-0 rounded-lg border px-2 py-1 text-center text-lg font-black tabular-nums ${textColor}`}
        style={{ borderColor: `${color}40`, background: `${color}10` }}
      >
        {value}%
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
  const { isDemoMode, startDemo, stopDemo } = useDemoContext();

  const handleStopDemo = () => {
    stopDemo();
    navigate('/');
  };

  // ── Thresholds ──────────────────────────────────────────────────────────────
  const [thresholds, setThresholds] = useState<Thresholds>(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      return stored ? (JSON.parse(stored) as Thresholds) : DEFAULTS;
    } catch {
      return DEFAULTS;
    }
  });
  const [saved, setSaved] = useState(false);

  const update = (key: keyof Thresholds) => (val: number) => {
    setThresholds((prev) => {
      const next = { ...prev, [key]: val };
      if (key === 'warn') {
        next.mute = Math.max(next.mute, val + 5);
        next.block = Math.max(next.block, next.mute + 5);
      } else if (key === 'mute') {
        next.warn = Math.min(next.warn, val - 5);
        next.block = Math.max(next.block, val + 5);
      } else {
        next.mute = Math.min(next.mute, val - 5);
        next.warn = Math.min(next.warn, next.mute - 5);
      }
      return next;
    });
    setSaved(false);
  };

  const handleSave = () => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(thresholds));
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleReset = () => {
    setThresholds(DEFAULTS);
    setSaved(false);
  };

  // ── Audio prefs ─────────────────────────────────────────────────────────────
  const [preferSystemAudio, setPreferSystemAudio] = useState(() =>
    localStorage.getItem('shield_prefer_system_audio') === 'true',
  );
  const [autoStart, setAutoStart] = useState(() =>
    localStorage.getItem('shield_auto_start') === 'true',
  );

  const saveAudioPrefs = () => {
    localStorage.setItem('shield_prefer_system_audio', String(preferSystemAudio));
    localStorage.setItem('shield_auto_start', String(autoStart));
  };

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
        <p className="mt-0.5 text-xs font-medium tracking-widest text-white/30">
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
              <p className="mt-0.5 text-xs text-white/30">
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
            className="mt-4 flex items-center gap-1.5 rounded-md border border-white/10 px-3 py-1.5 text-xs text-white/40 transition hover:border-white/20 hover:text-white/70"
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
          <p className="mt-4 text-xs text-white/20">
            To change these values, edit <code className="text-white/35">frontend/.env</code> and restart the dev server.
          </p>
        </Section>

        {/* ── Audio Preferences ─────────────────────────────────────────────── */}
        <Section
          icon={<Mic className="h-4 w-4" />}
          title="Audio Capture"
          subtitle="Preferences for the native audio IPC bridge"
        >
          <div className="divide-y divide-white/4">
            {/* Prefer system audio */}
            <div className="flex items-center justify-between py-3">
              <div className="flex items-start gap-3">
                <MonitorSpeaker className="mt-0.5 h-4 w-4 shrink-0 text-white/30" />
                <div>
                  <p className="text-sm font-medium text-white/70">Prefer System Audio</p>
                  <p className="text-xs text-white/30">
                    Default capture source is System Audio Loopback instead of Microphone
                  </p>
                </div>
              </div>
              <Toggle
                id="toggle-prefer-system-audio"
                enabled={preferSystemAudio}
                onChange={setPreferSystemAudio}
              />
            </div>

            {/* Auto-start */}
            <div className="flex items-center justify-between py-3">
              <div className="flex items-start gap-3">
                <Settings2 className="mt-0.5 h-4 w-4 shrink-0 text-white/30" />
                <div>
                  <p className="text-sm font-medium text-white/70">Auto-Start Capture</p>
                  <p className="text-xs text-white/30">
                    Automatically begin capturing when the Console page opens
                  </p>
                </div>
              </div>
              <Toggle
                id="toggle-auto-start"
                enabled={autoStart}
                onChange={setAutoStart}
              />
            </div>
          </div>

          <button
            id="save-audio-prefs-button"
            onClick={saveAudioPrefs}
            className="mt-4 flex items-center gap-1.5 rounded-md border border-white/10 px-3 py-1.5 text-xs text-white/40 transition hover:border-white/20 hover:text-white/70"
          >
            <Save className="h-3.5 w-3.5" />
            Save Audio Preferences
          </button>
        </Section>

        {/* ── Live Intercept & Delay Buffer ─────────────────────────────────── */}
        <Section
          icon={<Clock className="h-4 w-4" />}
          title="Live Audio Intercept & Delay Buffer"
          subtitle="Real-time prevention pipeline delay buffer configuration (Phase 2 Flagship)"
        >
          <div className="divide-y divide-white/4">
            {/* Enable Intercept Buffer */}
            <div className="flex items-center justify-between py-3">
              <div className="flex items-start gap-3">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" />
                <div>
                  <p className="text-sm font-medium text-white/70">Enable Intercept Buffer</p>
                  <p className="text-xs text-white/30">
                    Hold outgoing audio back in client-side ring buffer to replace flagged audio before playback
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
                <p className="text-xs text-white/25">Pipeline latency buffer (seconds)</p>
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
                <p className="text-xs text-white/30">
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
                      : 'border border-white/10 bg-white/5 text-white/40 hover:text-white'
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
                      : 'border border-white/10 bg-white/5 text-white/40 hover:text-white'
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
              <p className="text-xs text-white/30">
                Where censored audio plays. Applies when capture next starts.
              </p>
              <p className="mt-1 text-xs text-white/40" id="output-device-setup-hint">
                {platform === 'linux'
                  ? 'Linux lists only ALSA devices here; leave "System default" and route with ' +
                    'scripts/setup_virtual_sink.sh (up, then speak or listen) while capture runs.'
                  : virtualDeviceSetup(platform)}
              </p>
              {!isTauri() && (
                <p className="mt-1 text-xs text-white/25">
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

        {/* ── Moderation Thresholds ─────────────────────────────────────────── */}
        <Section
          icon={<Brain className="h-4 w-4" />}
          title="Moderation Thresholds"
          subtitle="Saved in this browser only — not sent to the backend"
        >
          <div className="mb-5 flex items-start gap-2 rounded-lg border border-amber-500/20 bg-amber-950/20 px-4 py-2.5">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" aria-hidden="true" />
            <p className="text-xs text-amber-300/80">
              These bands do not change live decisions yet. The backend decision engine uses its own
              server-side thresholds (PIPELINE_TOXICITY_THRESHOLD, PIPELINE_FUSION_MUTE_THRESHOLD, … in
              backend/.env).
            </p>
          </div>
          {/* Visual band legend */}
          <div className="mb-5 flex h-3 w-full overflow-hidden rounded-full">
            <div
              className="h-full"
              style={{
                width: `${thresholds.warn}%`,
                background: 'linear-gradient(90deg, #10b981, #34d399)',
              }}
              title={`Safe: 0–${thresholds.warn}%`}
            />
            <div
              className="h-full"
              style={{
                width: `${thresholds.mute - thresholds.warn}%`,
                background: 'linear-gradient(90deg, #fbbf24, #f97316)',
              }}
              title={`Warn: ${thresholds.warn}–${thresholds.mute}%`}
            />
            <div
              className="h-full"
              style={{
                width: `${thresholds.block - thresholds.mute}%`,
                background: 'linear-gradient(90deg, #f97316, #ef4444)',
              }}
              title={`Mute: ${thresholds.mute}–${thresholds.block}%`}
            />
            <div
              className="h-full flex-1"
              style={{ background: '#ef4444' }}
              title={`Block: ${thresholds.block}–100%`}
            />
          </div>

          {/* Sliders */}
          <div className="divide-y divide-white/4">
            {BANDS.map((band) => (
              <SliderRow
                key={band.key}
                label={band.label}
                sublabel={band.sublabel}
                value={thresholds[band.key]}
                min={5}
                max={95}
                color={band.color}
                textColor={band.textColor}
                onChange={update(band.key)}
              />
            ))}
          </div>

          {/* Legend */}
          <div className="mt-4 rounded-lg border border-white/6 bg-white/2 px-4 py-3">
            <p className="text-xs leading-relaxed text-white/30">
              Score &lt; <span className="font-bold text-emerald-400">{thresholds.warn}%</span> →{' '}
              <span className="text-emerald-400">ALLOW</span>
              &ensp;|&ensp;
              {thresholds.warn}–{thresholds.mute}% →{' '}
              <span className="text-amber-400">WARN</span>
              &ensp;|&ensp;
              {thresholds.mute}–{thresholds.block}% →{' '}
              <span className="text-orange-400">MUTE</span>
              &ensp;|&ensp;
              &gt; <span className="font-bold text-red-400">{thresholds.block}%</span> →{' '}
              <span className="text-red-400">BLOCK</span>
            </p>
          </div>

          {/* Footer actions */}
          <div className="mt-4 flex items-center justify-between">
            <button
              id="reset-thresholds-button"
              onClick={handleReset}
              className="text-xs text-white/25 underline-offset-2 transition hover:text-white/50 hover:underline"
            >
              Reset to defaults
            </button>

            <button
              id="save-settings-button"
              onClick={handleSave}
              className={`flex items-center gap-1.5 rounded-md px-4 py-2 text-sm font-semibold transition-all ${
                saved
                  ? 'bg-emerald-600 text-white'
                  : 'bg-indigo-600 text-white shadow-lg shadow-indigo-500/20 hover:bg-indigo-500'
              }`}
            >
              {saved ? (
                <CheckCircle className="h-3.5 w-3.5" />
              ) : (
                <Save className="h-3.5 w-3.5" />
              )}
              {saved ? 'Saved!' : 'Save Thresholds'}
            </button>
          </div>
        </Section>

      </div>
    </div>
  );
};

export default SettingsPage;
