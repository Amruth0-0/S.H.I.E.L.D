import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowRight, Shield, Mic, Zap, Brain, Play } from 'lucide-react';

import { useDemoContext } from '../context/DemoContext';

interface PipelineStep {
  index: string;
  icon: React.ReactNode;
  title: string;
  description: string;
  color: string;
}

const PIPELINE: PipelineStep[] = [
  {
    index: '01',
    icon: <Mic className="h-4 w-4" />,
    title: 'Capture',
    description: 'Native OS audio via Tauri IPC (mic + system loopback)',
    color: 'text-indigo-400',
  },
  {
    index: '02',
    icon: <Brain className="h-4 w-4" />,
    title: 'Detect',
    description: 'Speech emotion recognition (SER) — 9 emotion classes',
    color: 'text-violet-400',
  },
  {
    index: '03',
    icon: <Zap className="h-4 w-4" />,
    title: 'Transcribe',
    description: 'Whisper ASR for high-risk audio segments',
    color: 'text-blue-400',
  },
  {
    index: '04',
    icon: <Shield className="h-4 w-4" />,
    title: 'Decide',
    description: 'Toxicity classification + decision engine (8 categories)',
    color: 'text-cyan-400',
  },
];

const STATS = [
  { value: '< 2s', label: 'PER-UTTERANCE LATENCY' },
  { value: '9', label: 'EMOTION CLASSES' },
  { value: '8', label: 'TOXICITY CATEGORIES' },
];

const HomePage: React.FC = () => {
  const { startDemo, isDemoMode } = useDemoContext();
  const navigate = useNavigate();

  const handleTryDemo = () => {
    startDemo();
    navigate('/console');
  };

  return (
    <div className="flex min-h-full flex-col">
      {/* Active Development Banner */}
      <div className="border-b border-white/6 bg-white/3 px-8 py-2.5">
        <div className="mx-auto flex max-w-6xl items-center gap-2">
          <span className="flex h-1.5 w-1.5 rounded-full bg-emerald-400" />
          <span className="text-xs font-medium tracking-widest text-white/50">
            ACTIVE DEVELOPMENT · V0.1
          </span>
          {isDemoMode && (
            <>
              <span className="text-white/20">·</span>
              <span className="text-xs font-semibold tracking-widest text-indigo-400 animate-pulse">
                DEMO MODE ACTIVE
              </span>
            </>
          )}
        </div>
      </div>

      {/* Hero Section */}
      <div className="relative flex flex-1 items-start">

        <div className="relative z-10 mx-auto grid w-full max-w-6xl grid-cols-1 gap-12 px-8 py-14 lg:grid-cols-2 lg:items-center">
          {/* Left — Hero copy */}
          <div>
            <h1 className="text-5xl font-black leading-[1.1] tracking-tight text-white lg:text-6xl">
              <span className="text-indigo-400">S</span>mart{' '}
              <span className="text-indigo-400">S</span>ystem for
              <br />
              <span className="text-indigo-400">H</span>armful{' '}
              <span className="text-indigo-400">I</span>nteraction
              <br />
              <span className="text-indigo-400">E</span>valuation{' '}
              <span className="text-white/90">&amp;</span>
              <br />
              <span className="text-indigo-400">L</span>ive{' '}
              <span className="text-indigo-400">D</span>etection
              <span className="text-indigo-400">.</span>
            </h1>

            <p className="mt-6 max-w-md text-sm leading-relaxed text-white/50">
              S.H.I.E.L.D. is an AI-powered voice moderation platform for safer online
              communication. A multi-stage pipeline —{' '}
              <span className="text-white/70">emotion</span> →{' '}
              <span className="text-white/70">transcription</span> →{' '}
              <span className="text-white/70">toxicity</span> — guards live conversations at
              low latency.
            </p>

            <div className="mt-8 flex flex-col gap-3 sm:flex-row sm:items-center">
              {/* Try Live Demo — primary CTA */}
              <button
                id="try-demo-button"
                onClick={handleTryDemo}
                className="group relative flex items-center gap-2 overflow-hidden rounded-md bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/30 transition hover:bg-indigo-500"
                aria-label="Try live demo mode"
              >
                {/* Animated shimmer */}
                <span
                  className="pointer-events-none absolute inset-0 -translate-x-full animate-[shimmer_2.5s_ease-in-out_infinite] bg-gradient-to-r from-transparent via-white/15 to-transparent"
                  aria-hidden="true"
                />
                <Play className="h-3.5 w-3.5 fill-current" />
                Try Live Demo
              </button>

              {/* Launch console — secondary */}
              <Link
                to="/console"
                id="launch-console-button"
                className="flex items-center gap-2 rounded-md border border-white/15 px-5 py-2.5 text-sm font-medium text-white/70 transition hover:border-white/30 hover:text-white"
              >
                Launch Console
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>

              <Link
                to="/analytics"
                className="hidden items-center rounded-md border border-white/10 px-5 py-2.5 text-sm font-medium text-white/50 transition hover:border-white/20 hover:text-white/70 sm:flex"
              >
                Analytics
              </Link>
            </div>

            {/* Demo callout */}
            <p className="mt-3 text-xs text-white/30">
              <span className="text-indigo-400">↑</span>{' '}
              No backend required — runs entirely in the browser
            </p>

            {/* Stats */}
            <div className="mt-10 flex items-center divide-x divide-white/10">
              {STATS.map((stat) => (
                <div key={stat.label} className="pr-8 first:pl-0 last:pr-0 [&:not(:first-child)]:pl-8">
                  <p className="text-3xl font-black text-white">{stat.value}</p>
                  <p className="mt-0.5 text-xs font-medium tracking-widest text-white/30">
                    {stat.label}
                  </p>
                </div>
              ))}
            </div>
          </div>

          {/* Right — Pipeline card */}
          <div className="rounded-xl border border-white/10 bg-white/4 p-1">
            <div className="flex items-center justify-between rounded-lg border border-white/6 bg-black/40 px-4 py-2.5">
              <span className="text-xs font-medium tracking-widest text-white/40">
                MODERATION PIPELINE
              </span>
              <span className="flex h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.6)]" />
            </div>

            <div className="mt-1 flex flex-col gap-1 p-1">
              {PIPELINE.map((step, i) => (
                <div
                  key={step.index}
                  className={`flex items-start gap-4 rounded-lg border border-white/5 bg-white/3 px-4 py-3.5 transition-all ${
                    i === 0 ? 'ring-1 ring-indigo-500/30 bg-indigo-500/8' : ''
                  }`}
                >
                  <div className={`mt-0.5 ${step.color}`}>{step.icon}</div>
                  <div className="flex-1">
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-white/20">{step.index}</span>
                      <span className="text-sm font-semibold text-white">{step.title}</span>
                    </div>
                    <p className="mt-0.5 text-xs text-white/40">{step.description}</p>
                  </div>
                </div>
              ))}
            </div>

            {/* Demo prompt inside card */}
            <button
              onClick={handleTryDemo}
              className="group mt-1 flex w-full items-center justify-center gap-2 rounded-lg border border-dashed border-indigo-500/30 bg-indigo-500/5 py-3 text-xs font-medium text-indigo-400/70 transition hover:border-indigo-500/50 hover:text-indigo-400"
              id="demo-card-button"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              Watch the pipeline in action — Try Demo
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default HomePage;
