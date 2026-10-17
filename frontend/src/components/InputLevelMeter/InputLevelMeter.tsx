import React, { useSyncExternalStore } from 'react';
import { MicOff } from 'lucide-react';
import { useHealthCheck } from '../../hooks/useHealthCheck';
import {
  getLevel,
  levelHint,
  NO_SPEECH_AFTER_MS,
  subscribeLevel,
  toDbfs,
} from '../../services/inputLevel';
import { speechThresholdRms } from '../../services/micCalibration';

interface InputLevelMeterProps {
  /** Capture is running (frames are being produced). */
  active: boolean;
}

/** Position on a −60…0 dBFS scale, 0–100 %. */
const pct = (rms: number) => ((toDbfs(rms) + 60) / 60) * 100;

/**
 * InputLevelMeter
 *
 * The real level of the audio being sent to the backend, with a mark at the
 * level the backend's VAD engine needs to hear speech (/health `vad_engine`),
 * and a plain-language hint when the input is too quiet or no speech has been
 * detected for a while.
 */
const InputLevelMeter: React.FC<InputLevelMeterProps> = ({ active }) => {
  const level = useSyncExternalStore(subscribeLevel, getLevel);
  const { engineConfig } = useHealthCheck();
  const speechRms = speechThresholdRms(engineConfig?.vadEngine);
  const live = active && level.startedAt !== null;
  const db = Math.round(toDbfs(level.rms));
  const loudEnough = level.rms >= speechRms;
  const hint = live ? levelHint(level, Date.now(), speechRms) : null;

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium tracking-widest text-white/50">INPUT LEVEL</span>
        <span className="tabular-nums text-white/60">{live ? `${db} dB` : 'not capturing'}</span>
      </div>
      <div
        role="meter"
        aria-label="Microphone input level"
        aria-valuemin={-60}
        aria-valuemax={0}
        aria-valuenow={live ? db : -60}
        aria-valuetext={live ? `${db} decibels${loudEnough ? ', loud enough for speech' : ', below speech level'}` : 'Not capturing'}
        className="relative h-2.5 overflow-hidden rounded-full bg-white/8"
      >
        <div
          className={`h-full rounded-full transition-[width] duration-150 motion-reduce:transition-none ${
            loudEnough ? 'bg-emerald-400' : 'bg-white/40'
          }`}
          style={{ width: `${live ? pct(level.rms) : 0}%` }}
        />
        {/* Speech threshold of the backend's voice-activity detector. */}
        <div
          className="absolute inset-y-0 w-0.5 bg-amber-300"
          style={{ left: `${pct(speechRms)}%` }}
          title="Speech is detected above this level"
          aria-hidden="true"
        />
      </div>

      {hint && (
        <p role="status" className="flex items-start gap-1.5 text-xs text-amber-300">
          <MicOff className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          {hint === 'quiet'
            ? `Too quiet to detect speech (loudest ${Math.round(toDbfs(level.recentPeak))} dB, needs ${Math.round(
                toDbfs(speechRms),
              )} dB). Raise the microphone gain or move closer.`
            : `Audio is arriving, but no speech was detected for ${NO_SPEECH_AFTER_MS / 1000} s. Speak up or check the input device.`}
        </p>
      )}
    </div>
  );
};

export default InputLevelMeter;
