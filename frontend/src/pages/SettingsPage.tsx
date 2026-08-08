import React, { useState } from 'react';

import { Save } from 'lucide-react';

// ─── Types ────────────────────────────────────────────────────────────────────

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
  color: string;
  trackColor: string;
  thumbColor: string;
  textColor: string;
}[] = [
  {
    key: 'warn',
    label: 'Warn',
    color: '#fbbf24',
    trackColor: '#fbbf24',
    thumbColor: '#fbbf24',
    textColor: 'text-amber-400',
  },
  {
    key: 'mute',
    label: 'Mute',
    color: '#f97316',
    trackColor: '#f97316',
    thumbColor: '#f97316',
    textColor: 'text-orange-400',
  },
  {
    key: 'block',
    label: 'Block',
    color: '#ef4444',
    trackColor: '#ef4444',
    thumbColor: '#ef4444',
    textColor: 'text-red-400',
  },
];

// ─── Slider Row ───────────────────────────────────────────────────────────────

interface SliderRowProps {
  label: string;
  value: number;
  min: number;
  max: number;
  color: string;
  textColor: string;
  onChange: (val: number) => void;
}

function SliderRow({ label, value, min, max, color, textColor, onChange }: SliderRowProps) {
  const pct = ((value - min) / (max - min)) * 100;

  return (
    <div className="flex items-center gap-6 py-3">
      {/* Label */}
      <div className="w-24 shrink-0">
        <p className="text-xs font-medium tracking-widest text-white/30">THRESHOLD</p>
        <p className={`text-base font-black ${textColor}`}>{label}</p>
      </div>

      {/* Slider */}
      <div className="relative flex-1">
        {/* Track background */}
        <div className="h-1 w-full rounded-full bg-white/10" />
        {/* Filled portion */}
        <div
          className="absolute top-0 h-1 rounded-full"
          style={{ width: `${pct}%`, background: color }}
        />
        {/* Input */}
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
        {/* Thumb */}
        <div
          className="absolute top-1/2 h-4 w-4 -translate-y-1/2 rounded-full shadow-lg transition-all"
          style={{
            left: `calc(${pct}% - 8px)`,
            background: color,
            boxShadow: `0 0 8px ${color}80`,
          }}
        />
      </div>

      {/* Value */}
      <div className={`w-14 shrink-0 text-right text-2xl font-black tabular-nums ${textColor}`}>
        {value}%
      </div>
    </div>
  );
}

// ─── Page ─────────────────────────────────────────────────────────────────────

const SettingsPage: React.FC = () => {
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
      // Enforce ordering: warn < mute < block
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

  return (
    <div className="flex flex-col gap-0">
      {/* Header */}
      <div className="border-b border-white/6 px-8 py-5">
        <h1 className="text-2xl font-black text-white">Settings</h1>
        <p className="mt-0.5 text-xs font-medium tracking-widest text-white/30">
          MODERATION THRESHOLDS · DECISION ENGINE
        </p>
      </div>

      {/* Body */}
      <div className="px-8 py-6">
        <div className="max-w-2xl rounded-lg border border-white/8 bg-white/3">
          {/* Card Header */}
          <div className="border-b border-white/6 px-6 py-3">
            <p className="text-xs font-medium tracking-widest text-white/30">
              TOXICITY SCORE BANDS
            </p>
          </div>

          {/* Sliders */}
          <div className="divide-y divide-white/4 px-6">
            {BANDS.map((band) => (
              <SliderRow
                key={band.key}
                label={band.label}
                value={thresholds[band.key]}
                min={0}
                max={100}
                color={band.color}
                textColor={band.textColor}
                onChange={update(band.key)}
              />
            ))}
          </div>

          {/* Footer */}
          <div className="flex items-center justify-between border-t border-white/6 px-6 py-4">
            <p className="max-w-md text-xs leading-relaxed text-white/25">
              Utterances below Warn are{' '}
              <span className="font-semibold text-emerald-400">ALLOWED</span>. Between Warn and
              Mute ={' '}
              <span className="font-semibold text-amber-400">WARNED</span>. Between Mute and
              Block ={' '}
              <span className="font-semibold text-orange-400">MUTED</span>. Above Block ={' '}
              <span className="font-semibold text-red-400">BLOCKED</span>.
            </p>
            <button
              id="save-settings-button"
              onClick={handleSave}
              className={`flex shrink-0 items-center gap-1.5 rounded-md px-4 py-2 text-sm font-semibold transition-all ${
                saved
                  ? 'bg-emerald-600 text-white'
                  : 'bg-indigo-600 text-white hover:bg-indigo-500 shadow-lg shadow-indigo-500/20'
              }`}
            >
              <Save className="h-3.5 w-3.5" />
              {saved ? 'Saved!' : 'Save'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default SettingsPage;
