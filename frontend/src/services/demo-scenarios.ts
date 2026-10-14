/**
 * demo-scenarios.ts
 *
 * Curated dataset of realistic moderation scenarios for the demo mode.
 *
 * Simulates a gaming voice-chat session that progresses through phases:
 *   1. Casual safe conversation
 *   2. Mild frustration and trash-talk (warn)
 *   3. Escalation — insults and aggression (mask)
 *   4. Serious toxicity / threats (mute)
 *   5. De-escalation back to normal
 *
 * Each scenario includes transcript text, matched emotion, toxicity
 * classification, severity, and the action the decision engine would take.
 */

import type {
  Emotion,
  Severity,
  ModerationAction,
} from '../types';

export interface DemoScenario {
  transcript: string;
  emotion: Emotion;
  emotionConfidence: number;
  toxicityLabel: string;
  toxicityConfidence: number;
  severity: Severity;
  action: ModerationAction;
}

/**
 * Ordered script of events. The demo plays through these in sequence
 * to tell a realistic story arc.
 */
export const DEMO_SCENARIOS: DemoScenario[] = [
  // ── Phase 1: Safe casual conversation ──────────────────────────────────
  {
    transcript: "Hey everyone, ready for the match?",
    emotion: 'happy',
    emotionConfidence: 0.91,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.04,
    severity: 'safe',
    action: 'allow',
  },
  {
    transcript: "Yeah let's go, I've been warming up all morning.",
    emotion: 'happy',
    emotionConfidence: 0.85,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.06,
    severity: 'safe',
    action: 'allow',
  },
  {
    transcript: "Nice shot! That was really clean.",
    emotion: 'surprise',
    emotionConfidence: 0.78,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.03,
    severity: 'safe',
    action: 'allow',
  },
  {
    transcript: "Good game so far, pretty evenly matched.",
    emotion: 'neutral',
    emotionConfidence: 0.88,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.05,
    severity: 'safe',
    action: 'allow',
  },

  // ── Phase 2: Mild frustration — warning territory ─────────────────────
  {
    transcript: "Come on, that was clearly a foul!",
    emotion: 'angry',
    emotionConfidence: 0.62,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.28,
    severity: 'safe',
    action: 'allow',
  },
  {
    transcript: "Are you blind? How did you miss that?",
    emotion: 'angry',
    emotionConfidence: 0.74,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.41,
    severity: 'warn',
    action: 'warn',
  },
  {
    transcript: "This is getting ridiculous, ref needs glasses.",
    emotion: 'disgust',
    emotionConfidence: 0.68,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.38,
    severity: 'warn',
    action: 'warn',
  },
  {
    transcript: "Whatever, just play fair next time.",
    emotion: 'sad',
    emotionConfidence: 0.55,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.15,
    severity: 'safe',
    action: 'allow',
  },

  // ── Phase 3: Escalation — masking (offensive, P(toxic) 0.50–0.70) ────────────────────────────────────
  {
    transcript: "You're actually the worst player I've ever seen.",
    emotion: 'angry',
    emotionConfidence: 0.82,
    toxicityLabel: 'offensive',
    toxicityConfidence: 0.64,
    severity: 'flag',
    action: 'mask',
  },
  {
    transcript: "Stop feeding and ruining the game for everyone!",
    emotion: 'angry',
    emotionConfidence: 0.88,
    toxicityLabel: 'offensive',
    toxicityConfidence: 0.72,
    severity: 'flag',
    action: 'mask',
  },
  {
    transcript: "Nobody wants you on the team, just leave.",
    emotion: 'disgust',
    emotionConfidence: 0.79,
    toxicityLabel: 'offensive',
    toxicityConfidence: 0.68,
    severity: 'flag',
    action: 'mask',
  },

  // ── Phase 4: Serious toxicity — mute territory ────────────────────────
  {
    transcript: "You absolute piece of garbage, uninstall the game.",
    emotion: 'angry',
    emotionConfidence: 0.95,
    toxicityLabel: 'toxic',
    toxicityConfidence: 0.89,
    severity: 'mute',
    action: 'mute',
  },
  {
    transcript: "I swear if you do that again I'll find you.",
    emotion: 'angry',
    emotionConfidence: 0.93,
    toxicityLabel: 'toxic',
    toxicityConfidence: 0.91,
    severity: 'mute',
    action: 'mute',
  },
  {
    transcript: "You're nothing but a worthless waste of space.",
    emotion: 'angry',
    emotionConfidence: 0.96,
    toxicityLabel: 'toxic',
    toxicityConfidence: 0.87,
    severity: 'mute',
    action: 'mute',
  },

  // ── Phase 5: De-escalation ────────────────────────────────────────────
  {
    transcript: "Okay okay, I'm sorry. That was out of line.",
    emotion: 'sad',
    emotionConfidence: 0.72,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.12,
    severity: 'safe',
    action: 'allow',
  },
  {
    transcript: "Let's just focus on the game and have fun.",
    emotion: 'neutral',
    emotionConfidence: 0.81,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.07,
    severity: 'safe',
    action: 'allow',
  },
  {
    transcript: "Good play there, nice teamwork.",
    emotion: 'happy',
    emotionConfidence: 0.84,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.04,
    severity: 'safe',
    action: 'allow',
  },
  {
    transcript: "GG everyone, that was intense. See you next round.",
    emotion: 'happy',
    emotionConfidence: 0.90,
    toxicityLabel: 'safe',
    toxicityConfidence: 0.03,
    severity: 'safe',
    action: 'allow',
  },
];

/**
 * A single demo upload result used when simulating file analysis.
 */
export const DEMO_UPLOAD_SCENARIO: DemoScenario = {
  transcript:
    "I'm telling you, if you pull that stunt one more time, you're done. Nobody wants to deal with your garbage anymore.",
  emotion: 'angry',
  emotionConfidence: 0.87,
  toxicityLabel: 'toxic',
  toxicityConfidence: 0.74,
  severity: 'mute',
  action: 'mute',
};
