import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle, Mic, MicOff, Volume2 } from 'lucide-react';
import { useAudioStreamContext } from '../../context/AudioStreamContext';
import { useHealthCheck } from '../../hooks/useHealthCheck';
import { detectPlatform } from '../../services/audioDeviceGuidance';
import { getLevel, subscribeFrames, toDbfs } from '../../services/inputLevel';
import {
  analyseCalibration,
  CALIBRATION_MS,
  gainHint,
  type CalibrationResult,
} from '../../services/micCalibration';

/** How long to wait for the first captured frame before giving up. */
const FIRST_FRAME_TIMEOUT_MS = 8_000;

type Phase = 'idle' | 'starting' | 'listening' | 'done' | 'error';

interface Outcome {
  result: CalibrationResult;
  /** The backend called at least one chunk speech while the user spoke. */
  backendHeardSpeech: boolean;
}

const VERDICT_TEXT: Record<CalibrationResult['verdict'], string> = {
  ok: 'Level is good: the backend will pick up normal speech.',
  too_quiet: 'Too quiet: quiet words may be missed.',
  too_loud: 'Too loud: the microphone is close to clipping.',
  no_signal: 'No signal: the microphone is muted or the wrong input device is selected.',
};

/**
 * MicCalibration
 *
 * Settings → Audio Capture → "Calibrate microphone": the user reads a sentence
 * for CALIBRATION_MS while the app's capture runs (started here if needed, and
 * stopped again afterwards). Shows the speech level against what the backend's
 * VAD needs and recommends an input-gain change (services/micCalibration.ts).
 */
const MicCalibration: React.FC = () => {
  const capture = useAudioStreamContext();
  const { engineConfig } = useHealthCheck();
  const [phase, setPhase] = useState<Phase>('idle');
  const [remainingMs, setRemainingMs] = useState(CALIBRATION_MS);
  const [liveDb, setLiveDb] = useState<number | null>(null);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [error, setError] = useState<string | null>(null);
  const cleanup = useRef<(() => void) | null>(null);

  useEffect(() => () => cleanup.current?.(), []);

  const calibrate = async () => {
    setOutcome(null);
    setError(null);
    setLiveDb(null);
    setRemainingMs(CALIBRATION_MS);
    setPhase('starting');
    const startedHere = !capture.isStreaming;
    const frames: number[] = [];
    let startedAt: number | null = null;
    let tick: ReturnType<typeof setInterval> | null = null;
    let firstFrameTimer: ReturnType<typeof setTimeout> | null = null;

    let finished = false;
    const finish = (failure?: string) => {
      if (finished) return;
      finished = true;
      unsubscribe();
      if (tick) clearInterval(tick);
      if (firstFrameTimer) clearTimeout(firstFrameTimer);
      cleanup.current = null;
      if (startedHere) capture.stopStreaming();
      if (failure) {
        setError(failure);
        setPhase('error');
        return;
      }
      const lastSpeechAt = getLevel().lastSpeechAt;
      setOutcome({
        result: analyseCalibration(frames, engineConfig?.vadEngine),
        backendHeardSpeech: startedAt !== null && lastSpeechAt !== null && lastSpeechAt >= startedAt,
      });
      setPhase('done');
    };

    const unsubscribe = subscribeFrames((rms) => {
      if (startedAt === null) {
        startedAt = Date.now();
        if (firstFrameTimer) clearTimeout(firstFrameTimer);
        setPhase('listening');
        tick = setInterval(() => {
          const left = CALIBRATION_MS - (Date.now() - (startedAt ?? Date.now()));
          setRemainingMs(Math.max(0, left));
          if (left <= 0) finish();
        }, 100);
      }
      frames.push(rms);
      setLiveDb(Math.round(toDbfs(rms)));
    });
    cleanup.current = () => finish('Calibration was interrupted.');

    firstFrameTimer = setTimeout(
      () => finish('No audio arrived from the microphone. Check the input device and try again.'),
      FIRST_FRAME_TIMEOUT_MS,
    );
    if (startedHere) {
      try {
        await capture.startStreaming();
      } catch (e) {
        finish(e instanceof Error ? e.message : 'Could not start audio capture.');
      }
    }
  };

  const busy = phase === 'starting' || phase === 'listening';
  const result = outcome?.result;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-start justify-between gap-4">
        <div className="flex items-start gap-3">
          <Mic className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" />
          <div>
            <p className="text-sm font-medium text-white/80">Calibrate microphone</p>
            <p className="text-xs text-white/50">
              Press the button and read a sentence at your normal volume for {CALIBRATION_MS / 1000} seconds.
              {capture.isStreaming ? '' : ' Capture starts for the test and stops afterwards.'}
            </p>
          </div>
        </div>
        <button
          type="button"
          id="mic-calibrate"
          onClick={calibrate}
          disabled={busy}
          className="shrink-0 rounded-lg border border-indigo-400/30 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-500/25 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {phase === 'starting' ? 'Starting…' : phase === 'listening' ? 'Listening…' : 'Calibrate microphone'}
        </button>
      </div>

      {phase === 'listening' && (
        <p role="status" className="text-xs tabular-nums text-white/60">
          Speak now: {Math.ceil(remainingMs / 1000)} s left · input {liveDb ?? '–'} dB
        </p>
      )}

      {phase === 'error' && error && (
        <p role="alert" className="flex items-start gap-1.5 text-xs text-red-300">
          <MicOff className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          {error}
        </p>
      )}

      {phase === 'done' && result && (
        <div role="status" className="rounded-lg border border-white/8 bg-white/[0.03] p-3 text-xs text-white/70">
          <p className={`flex items-center gap-1.5 font-medium ${result.verdict === 'ok' ? 'text-emerald-300' : 'text-amber-300'}`}>
            {result.verdict === 'ok' ? (
              <CheckCircle className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            {VERDICT_TEXT[result.verdict]}
          </p>
          <p className="mt-1.5 tabular-nums">
            Your speech: {Math.round(result.speechDbfs)} dB (peak {Math.round(result.peakDbfs)} dB) · speech
            detection needs {Math.round(result.minimumDbfs)} dB
            {engineConfig?.vadEngine ? ` (${engineConfig.vadEngine} VAD)` : ''}.
          </p>
          <p className="mt-1">
            {outcome.backendHeardSpeech
              ? 'The backend detected speech during the test.'
              : 'The backend detected no speech during the test.'}
          </p>
          {result.recommendedGainDb !== 0 && (
            <p className="mt-1.5 text-white/80">
              Recommended: {result.recommendedGainDb > 0 ? 'raise' : 'lower'} the input gain by{' '}
              {Math.abs(result.recommendedGainDb)} dB. {gainHint(result.recommendedGainDb, detectPlatform())}
            </p>
          )}
        </div>
      )}
    </div>
  );
};

export default MicCalibration;
