import type { EngineConfig } from '../hooks/useHealthCheck';

// Backend decision rules (decisions.md D4). Built from /health `pipeline.config`
// when the backend reports it, else from the defaults in backend/app/config.py.
const DEFAULT_ENGINE: Required<Omit<EngineConfig, 'toxicityModel' | 'asrFallback' | 'vadEngine' | 'transcribeAll' | 'partialAsr'>> = {
  toxicityThreshold: 0.7,
  offensiveThreshold: 0.5,
  fusionMuteThreshold: 0.7,
  fusionMaskThreshold: 0.55,
  toxicMaskIgnoresEmotion: false,
};

export function decisionRules(config: EngineConfig | null) {
  // Fields the backend left out keep their defaults.
  const reported = Object.fromEntries(Object.entries(config ?? {}).filter(([, v]) => v !== undefined));
  const c = { ...DEFAULT_ENGINE, ...reported } as typeof DEFAULT_ENGINE;
  const f = (v: number) => v.toFixed(2);
  return [
    { label: 'Toxic', when: `P(toxic) ≥ ${f(c.toxicityThreshold)}, fusion ≥ ${f(c.fusionMuteThreshold)}`, action: 'MUTE', color: 'text-red-400' },
    {
      label: 'Toxic',
      when: c.toxicMaskIgnoresEmotion
        ? `P(toxic) ≥ ${f(c.toxicityThreshold)}, any emotion`
        : `P(toxic) ≥ ${f(c.toxicityThreshold)}, fusion ≥ ${f(c.fusionMaskThreshold)}`,
      action: 'MASK',
      color: 'text-purple-400',
    },
    { label: 'Offensive', when: `P(toxic) ≥ ${f(c.offensiveThreshold)}, fusion ≥ ${f(c.fusionMaskThreshold)}`, action: 'MASK', color: 'text-purple-400' },
    { label: 'Toxic / offensive', when: `fusion below ${f(c.fusionMaskThreshold)}`, action: 'WARN', color: 'text-amber-400' },
    { label: 'Safe, tense voice', when: 'emotion triggered', action: 'WARN', color: 'text-amber-400' },
    { label: 'Safe', when: 'otherwise', action: 'ALLOW', color: 'text-emerald-400' },
  ];
}
