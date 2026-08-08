import React, { useState } from 'react';
import { Upload, CheckCircle, Shield, Zap, Brain } from 'lucide-react';

import AudioUploader from '../components/AudioUploader';
import ProcessingPipeline from '../components/ProcessingPipeline';
import StatusCard from '../components/StatusCard';
import Loader from '../components/Loader';
import { useSessionContext } from '../context/SessionContext';
import { useProcessingStatus } from '../hooks/useProcessingStatus';
import { useHealthCheck } from '../hooks/useHealthCheck';
import type { AudioUploadResult } from '../types';
import { EMOTION_EMOJI, SEVERITY_COLORS } from '../utils/formatters';


// ─── Result Card ─────────────────────────────────────────────────────────────

function UploadResultPanel({ result }: { result: AudioUploadResult }) {
  const toxPct = Math.round(result.toxicity.confidence * 100);
  const emotionPct = Math.round(result.emotion.confidence * 100);

  const severityVariant =
    result.severity === 'mute' ? 'mute'
    : result.severity === 'flag' ? 'flag'
    : result.severity === 'warn' ? 'warn'
    : 'safe';

  return (
    <div className="flex flex-col gap-4 rounded-xl border border-white/8 bg-white/3 p-5">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/6 pb-4">
        <div className="flex items-center gap-2">
          <CheckCircle className="h-5 w-5 text-emerald-400" aria-hidden="true" />
          <p className="text-sm font-semibold text-white">Analysis Complete</p>
        </div>
        <span
          className={`rounded px-2 py-0.5 text-xs font-medium uppercase tracking-wider ${SEVERITY_COLORS[result.severity]}`}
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

      {/* Metrics grid */}
      <div className="grid grid-cols-3 gap-3">
        <StatusCard
          label="Emotion"
          value={`${EMOTION_EMOJI[result.emotion.emotion]} ${result.emotion.emotion}`}
          sublabel={`${emotionPct}% confidence`}
          variant="neutral"
        />
        <StatusCard
          label="Toxicity"
          value={`${toxPct}%`}
          sublabel={result.toxicity.label.replace(/_/g, ' ')}
          variant={severityVariant}
        />
        <StatusCard
          label="Decision"
          value={result.action.toUpperCase()}
          sublabel={`Severity: ${result.severity}`}
          variant={severityVariant}
        />
      </div>
    </div>
  );
}

// ─── Upload Guide ─────────────────────────────────────────────────────────────

function UploadGuide() {
  return (
    <div className="rounded-xl border border-white/6 bg-white/2 p-5">
      <p className="mb-4 text-xs font-medium tracking-widest text-white/30">HOW IT WORKS</p>
      <div className="flex flex-col gap-3">
        {[
          {
            icon: <Upload className="h-4 w-4 text-indigo-400" />,
            title: 'Upload Audio',
            description: 'Drop a WAV, MP3, or FLAC file. Max 100 MB.',
          },
          {
            icon: <Brain className="h-4 w-4 text-violet-400" />,
            title: 'Emotion + Transcription',
            description: 'SER and Whisper process your audio in parallel.',
          },
          {
            icon: <Zap className="h-4 w-4 text-amber-400" />,
            title: 'Toxicity Analysis',
            description: 'Text is classified across 8 harm categories.',
          },
          {
            icon: <Shield className="h-4 w-4 text-emerald-400" />,
            title: 'Decision',
            description: 'The decision engine determines ALLOW / WARN / FLAG / MUTE.',
          },
        ].map((step, idx) => (
          <div key={idx} className="flex items-start gap-3">
            <div className="mt-0.5 shrink-0">{step.icon}</div>
            <div>
              <p className="text-xs font-semibold text-white/70">{step.title}</p>
              <p className="text-xs text-white/35">{step.description}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ─── Page ─────────────────────────────────────────────────────────────────────

const UploadPage: React.FC = () => {
  const { activeSession, isLoading: sessionLoading } = useSessionContext();

  const { currentStage, elapsedMs } = useProcessingStatus(activeSession?.id);
  const { isOnline } = useHealthCheck();

  const [result, setResult] = useState<AudioUploadResult | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const handleUploadComplete = (res: AudioUploadResult) => {
    setResult(res);
    setUploadError(null);
  };

  const handleError = (message: string) => {
    setUploadError(message);
  };

  const handleNewUpload = () => {
    setResult(null);
    setUploadError(null);
  };

  return (
    <div className="flex flex-col gap-0">
      {/* Page header */}
      <div className="border-b border-white/6 px-8 py-5">
        <h1 className="text-2xl font-black text-white">Audio Upload</h1>
        <p className="mt-0.5 text-xs font-medium tracking-widest text-white/30">
          ANALYZE A PRE-RECORDED AUDIO FILE · WAV · MP3 · FLAC
        </p>
      </div>

      {/* Backend offline warning */}
      {!isOnline && (
        <div
          role="alert"
          className="mx-8 mt-4 flex items-center gap-2 rounded-lg border border-amber-500/20 bg-amber-950/20 px-4 py-2.5"
        >
          <span className="h-2 w-2 rounded-full bg-amber-400" aria-hidden="true" />
          <p className="text-xs text-amber-300">
            Backend is unreachable. Start the FastAPI server before uploading.
          </p>
        </div>
      )}

      {/* Body */}
      <div className="grid grid-cols-1 gap-8 px-8 py-6 lg:grid-cols-[1fr_320px]">
        {/* Left — Uploader + Result */}
        <div className="flex flex-col gap-6">
          {/* Session notice */}
          {!activeSession && !sessionLoading && (
            <div className="flex items-center justify-between rounded-lg border border-white/8 bg-white/3 px-4 py-3">
              <p className="text-xs text-white/40">
                A session will be created automatically when you upload.
              </p>
              {sessionLoading && <Loader size="sm" />}
            </div>
          )}

          {sessionLoading && (
            <div className="flex items-center gap-2 text-xs text-white/30">
              <Loader size="sm" label="Creating session…" />
            </div>
          )}

          {/* Processing pipeline strip (visible during upload) */}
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
          ) : (
            <AudioUploader
              sessionId={activeSession?.id ?? 'pending'}
              onUploadComplete={handleUploadComplete}
              onError={handleError}
            />
          )}

          {/* Global upload error */}
          {uploadError && !result && (
            <div
              role="alert"
              className="rounded-lg border border-red-500/20 bg-red-950/20 px-4 py-3 text-xs text-red-300"
            >
              {uploadError}
            </div>
          )}
        </div>

        {/* Right sidebar — guide */}
        <div className="flex flex-col gap-4">
          <UploadGuide />

          {/* Session status */}
          {activeSession && (
            <div className="rounded-lg border border-white/6 bg-white/2 px-4 py-3">
              <p className="mb-1 text-xs font-medium tracking-widest text-white/30">SESSION</p>
              <p className="font-mono text-xs text-indigo-400">{activeSession.id.slice(0, 16)}…</p>
              <p className="mt-0.5 text-xs text-white/25">
                {activeSession.eventCount} events
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default UploadPage;
