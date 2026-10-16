import React from 'react';
import { Mic, Brain, FileText, ShieldCheck, Zap } from 'lucide-react';
import type { ProcessingStage } from '../../types';

interface ProcessingPipelineProps {
  currentStage: ProcessingStage;
  elapsedMs?: number | null;
  /** When true, the pipeline renders as a compact horizontal strip */
  compact?: boolean;
}

interface StageDefinition {
  id: ProcessingStage;
  label: string;
  shortLabel: string;
  icon: React.ReactNode;
}

const STAGES: StageDefinition[] = [
  {
    id: 'capturing',
    label: 'Capturing Audio',
    shortLabel: 'Capture',
    icon: <Mic className="h-3.5 w-3.5" />,
  },
  {
    id: 'emotion_detection',
    label: 'Emotion Detection',
    shortLabel: 'Emotion',
    icon: <Brain className="h-3.5 w-3.5" />,
  },
  {
    id: 'transcription',
    label: 'Speech Transcription',
    shortLabel: 'Transcribe',
    icon: <FileText className="h-3.5 w-3.5" />,
  },
  {
    id: 'toxicity_analysis',
    label: 'Toxicity Analysis',
    shortLabel: 'Toxicity',
    icon: <Zap className="h-3.5 w-3.5" />,
  },
  {
    id: 'decision',
    label: 'Decision Generation',
    shortLabel: 'Decision',
    icon: <ShieldCheck className="h-3.5 w-3.5" />,
  },
];

type StageStatus = 'idle' | 'active' | 'done';

function getStageStatus(stageId: ProcessingStage, currentStage: ProcessingStage): StageStatus {
  const stageOrder = STAGES.map((s) => s.id);
  const currentIdx = stageOrder.indexOf(currentStage);
  const stageIdx = stageOrder.indexOf(stageId);

  if (currentStage === 'idle') return 'idle';
  if (stageIdx === currentIdx) return 'active';
  if (stageIdx < currentIdx) return 'done';
  return 'idle';
}

/**
 * ProcessingPipeline
 *
 * Animated 5-stage pipeline visualization showing where the current
 * audio chunk is in the moderation workflow.
 *
 * Stages: Capturing Audio → Emotion Detection → Speech Transcription
 *         → Toxicity Analysis → Decision Generation
 */
const ProcessingPipeline: React.FC<ProcessingPipelineProps> = ({
  currentStage,
  elapsedMs,
  compact = false,
}) => {
  if (currentStage === 'idle') {
    return (
      <div className="flex items-center gap-2 px-1 py-2 text-xs text-white/50">
        <span className="h-1.5 w-1.5 rounded-full bg-white/10" />
        Pipeline idle — awaiting audio
      </div>
    );
  }

  return (
    <div
      // Wraps rather than scrolls: the Console column is 420 px and clipped the last stages.
      className={`flex flex-wrap items-center gap-y-1 ${compact ? '' : 'px-1 py-2'}`}
      role="status"
      aria-label="Processing pipeline"
    >
      {STAGES.map((stage, idx) => {
        const stageStatus = getStageStatus(stage.id, currentStage);
        const isActive = stageStatus === 'active';
        const isDone = stageStatus === 'done';

        return (
          <React.Fragment key={stage.id}>
            {/* Stage Node */}
            <div
              className={`flex items-center gap-1.5 rounded-md px-2 py-1 transition-all duration-300 ${
                isActive
                  ? 'bg-indigo-500/15 text-indigo-300 ring-1 ring-indigo-500/30'
                  : isDone
                    ? 'text-emerald-500'
                    : 'text-white/50'
              }`}
              title={stage.label}
            >
              <span
                className={isActive ? 'animate-pulse' : ''}
                aria-hidden="true"
              >
                {stage.icon}
              </span>
              <span className="text-xs font-medium">
                {compact ? stage.shortLabel : stage.label}
              </span>
              {isActive && elapsedMs != null && (
                <span className="text-xs tabular-nums text-indigo-400/60">
                  {elapsedMs}ms
                </span>
              )}
            </div>

            {/* Connector arrow */}
            {idx < STAGES.length - 1 && (
              <svg
                className={`mx-0.5 h-3 w-3 shrink-0 transition-colors duration-300 ${
                  isDone ? 'text-emerald-600' : 'text-white/8'
                }`}
                viewBox="0 0 12 12"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M3 6h6M6 3l3 3-3 3"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
          </React.Fragment>
        );
      })}
    </div>
  );
};

export default ProcessingPipeline;
