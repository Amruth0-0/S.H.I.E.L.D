import React, { useState } from 'react';
import { Upload, Shield, Zap, Brain, FlaskConical } from 'lucide-react';

import AudioUploader from '../components/AudioUploader';
import ProcessingPipeline from '../components/ProcessingPipeline';
import UploadResultPanel from '../components/UploadResultPanel';
import Loader from '../components/Loader';
import { useSessionContext } from '../context/SessionContext';
import { useDemoContext } from '../context/DemoContext';
import { useProcessingStatus } from '../hooks/useProcessingStatus';
import { useHealthCheck } from '../hooks/useHealthCheck';
import { simulateUploadAnalysis } from '../services/demo.service';
import type { AudioUploadResult } from '../types';


// ─── Upload Guide ─────────────────────────────────────────────────────────────

function UploadGuide() {
  return (
    <div className="rounded-xl border border-white/6 bg-white/2 p-5">
      <p className="mb-4 text-xs font-medium tracking-widest text-white/50">HOW IT WORKS</p>
      <div className="flex flex-col gap-3">
        {[
          {
            icon: <Upload className="h-4 w-4 text-indigo-400" />,
            title: 'Upload Audio',
            description: 'Drop a WAV, MP3, or FLAC file. Max 25 MB / 2 min.',
          },
          {
            icon: <Brain className="h-4 w-4 text-violet-400" />,
            title: 'Emotion + Transcription',
            description: 'SER scores each 500 ms chunk; Whisper transcribes when emotion triggers.',
          },
          {
            icon: <Zap className="h-4 w-4 text-amber-400" />,
            title: 'Toxicity Analysis',
            description: 'The transcript is scored for toxicity (toxic / offensive / safe).',
          },
          {
            icon: <Shield className="h-4 w-4 text-emerald-400" />,
            title: 'Decision',
            description: 'The decision engine picks ALLOW / WARN / MASK (beep) / MUTE.',
          },
        ].map((step, idx) => (
          <div key={idx} className="flex items-start gap-3">
            <div className="mt-0.5 shrink-0">{step.icon}</div>
            <div>
              <p className="text-xs font-semibold text-white/70">{step.title}</p>
              <p className="text-xs text-white/60">{step.description}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ─── Demo Upload Panel ────────────────────────────────────────────────────────

function DemoUploadPanel({
  onResult,
  isAnalyzing,
}: {
  onResult: (r: AudioUploadResult) => void;
  isAnalyzing: boolean;
}) {
  const handleTrySample = async () => {
    const result = await simulateUploadAnalysis('sample-voice-chat.wav');
    onResult(result);
  };

  return (
    <div className="flex flex-col gap-4">
      {/* Demo notice */}
      <div className="flex items-start gap-2 rounded-lg border border-indigo-500/20 bg-indigo-950/20 px-4 py-3">
        <FlaskConical className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" aria-hidden="true" />
        <div>
          <p className="text-xs font-semibold text-indigo-300">Demo Mode — Simulated Upload</p>
          <p className="mt-0.5 text-xs text-indigo-300/60">
            No real backend is running. Click "Analyze Sample Audio" to simulate the full
            pipeline with a pre-scripted voice-chat clip.
          </p>
        </div>
      </div>

      {/* Sample audio card */}
      <div className="flex items-center justify-between rounded-lg border border-white/8 bg-white/3 px-4 py-3.5">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-white/10 bg-white/5">
            <Upload className="h-4 w-4 text-white/60" />
          </div>
          <div>
            <p className="text-sm font-semibold text-white/80">sample-voice-chat.wav</p>
            <p className="text-xs text-white/50">Demo audio • ~12 seconds • 16 kHz mono</p>
          </div>
        </div>
        <button
          id="demo-analyze-sample-button"
          onClick={handleTrySample}
          disabled={isAnalyzing}
          className="flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-500 disabled:opacity-50"
        >
          {isAnalyzing ? <Loader size="sm" /> : <Zap className="h-3.5 w-3.5" />}
          {isAnalyzing ? 'Analyzing…' : 'Analyze Sample Audio'}
        </button>
      </div>

      <p className="text-center text-xs text-white/50">
        — or drop your own file when connected to the backend —
      </p>
    </div>
  );
}

// ─── Page ─────────────────────────────────────────────────────────────────────

const UploadPage: React.FC = () => {
  const { activeSession, isLoading: sessionLoading } = useSessionContext();
  const { isDemoMode, demoSessionId } = useDemoContext();

  // Without an active session the upload creates one: the backend makes a new
  // session id owned by the caller on first use.
  const [uploadSessionId] = useState(() => `upload-${crypto.randomUUID()}`);
  const sessionId = isDemoMode ? (demoSessionId ?? 'demo') : (activeSession?.id ?? uploadSessionId);
  const { currentStage, elapsedMs } = useProcessingStatus(
    isDemoMode ? (demoSessionId ?? undefined) : activeSession?.id,
  );
  const { isOnline, hasChecked, modelsReady, pipelineMode } = useHealthCheck();

  const [result, setResult] = useState<AudioUploadResult | null>(null);
  const [isDemoAnalyzing, setIsDemoAnalyzing] = useState(false);

  // Upload errors are shown by AudioUploader itself (with a Retry button).
  const handleUploadComplete = (res: AudioUploadResult) => setResult(res);
  const handleNewUpload = () => setResult(null);

  const handleDemoResult = async (res: AudioUploadResult) => {
    setIsDemoAnalyzing(true);
    // Small delay to ensure processing pipeline animation runs first
    await new Promise((r) => setTimeout(r, 200));
    setIsDemoAnalyzing(false);
    setResult(res);
  };

  return (
    <div className="flex flex-col gap-0">
      {/* Page header */}
      <div className="border-b border-white/6 px-8 py-5">
        <div className="flex items-center gap-3">
          <h1 className="text-2xl font-black text-white">Audio Upload</h1>
          {isDemoMode && (
            <span className="flex items-center gap-1 rounded-full border border-indigo-500/40 bg-indigo-500/10 px-2 py-0.5 text-[10px] font-bold tracking-widest text-indigo-400">
              <FlaskConical className="h-2.5 w-2.5" />
              DEMO
            </span>
          )}
        </div>
        <p className="mt-0.5 text-xs font-medium tracking-widest text-white/50">
          ANALYZE A PRE-RECORDED AUDIO FILE · WAV · MP3 · FLAC
        </p>
      </div>

      {/* Backend warnings — only when not in demo mode, after the first health check */}
      {!isDemoMode && hasChecked && !isOnline && (
        <div
          role="alert"
          className="mx-8 mt-4 flex items-center gap-2 rounded-lg border border-amber-500/20 bg-amber-950/20 px-4 py-2.5"
        >
          <span className="h-2 w-2 rounded-full bg-amber-400" aria-hidden="true" />
          <p className="text-xs text-amber-300">
            Backend is unreachable. Start the FastAPI server (see backend/README.md) before uploading,
            or launch Demo Mode from Settings.
          </p>
        </div>
      )}
      {!isDemoMode && isOnline && modelsReady === false && (
        <div
          role="alert"
          className="mx-8 mt-4 flex items-center gap-2 rounded-lg border border-amber-500/20 bg-amber-950/20 px-4 py-2.5"
        >
          <span className="h-2 w-2 rounded-full bg-amber-400" aria-hidden="true" />
          <p className="text-xs text-amber-300">
            The backend is running without its moderation models, so uploads will fail. Fetch them with
            scripts/fetch_models.sh and restart the backend (Settings → System Status shows which model is missing).
          </p>
        </div>
      )}
      {!isDemoMode && isOnline && pipelineMode === 'mock' && (
        <div className="mx-8 mt-4 flex items-center gap-2 rounded-lg border border-indigo-500/20 bg-indigo-950/20 px-4 py-2.5">
          <span className="h-2 w-2 rounded-full bg-indigo-400" aria-hidden="true" />
          <p className="text-xs text-indigo-300">
            Backend runs with PIPELINE_MODE=mock: results come from mock models, not real moderation.
          </p>
        </div>
      )}

      {/* Body */}
      <div className="grid grid-cols-1 gap-8 px-8 py-6 lg:grid-cols-[1fr_320px]">
        {/* Left — Uploader + Result */}
        <div className="flex flex-col gap-6">
          {/* Session notice — only when not in demo mode */}
          {!isDemoMode && !activeSession && !sessionLoading && (
            <div className="flex items-center justify-between rounded-lg border border-white/8 bg-white/3 px-4 py-3">
              <p className="text-xs text-white/60">
                A session will be created automatically when you upload.
              </p>
              {sessionLoading && <Loader size="sm" />}
            </div>
          )}

          {!isDemoMode && sessionLoading && (
            <div className="flex items-center gap-2 text-xs text-white/50">
              <Loader size="sm" label="Creating session…" />
            </div>
          )}

          {/* Processing pipeline strip (visible during upload / demo analysis) */}
          {currentStage !== 'idle' && (
            <div className="rounded-lg border border-white/6 bg-white/2 px-4 py-2 overflow-x-auto">
              <ProcessingPipeline currentStage={currentStage} elapsedMs={elapsedMs} compact />
            </div>
          )}

          {/* Result display */}
          {result ? (
            <div className="flex flex-col gap-4">
              <UploadResultPanel result={result} />
              <button
                id="upload-new-file-button"
                onClick={handleNewUpload}
                className="flex items-center justify-center gap-2 rounded-md border border-white/12 py-2.5 text-sm font-medium text-white/50 transition hover:border-white/25 hover:text-white/80"
              >
                <Upload className="h-4 w-4" />
                Analyze Another File
              </button>
            </div>
          ) : isDemoMode ? (
            /* Demo upload panel */
            <DemoUploadPanel onResult={handleDemoResult} isAnalyzing={isDemoAnalyzing} />
          ) : (
            <AudioUploader sessionId={sessionId} onUploadComplete={handleUploadComplete} />
          )}
        </div>

        {/* Right sidebar — guide */}
        <div className="flex flex-col gap-4">
          <UploadGuide />

          {/* Session status */}
          {!isDemoMode && activeSession && (
            <div className="rounded-lg border border-white/6 bg-white/2 px-4 py-3">
              <p className="mb-1 text-xs font-medium tracking-widest text-white/50">SESSION</p>
              <p className="font-mono text-xs text-indigo-400">{activeSession.id.slice(0, 16)}…</p>
              <p className="mt-0.5 text-xs text-white/50">
                {activeSession.status === 'active' ? 'Live session' : 'Ended'} · results are saved to it
              </p>
            </div>
          )}

          {isDemoMode && (
            <div className="rounded-lg border border-indigo-500/20 bg-indigo-950/15 px-4 py-3">
              <p className="mb-1 text-xs font-medium tracking-widest text-indigo-400/60">DEMO SESSION</p>
              <p className="font-mono text-xs text-indigo-400">{demoSessionId?.slice(0, 16) ?? 'demo'}…</p>
              <p className="mt-0.5 text-xs text-white/50">Simulated — no real audio</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default UploadPage;
