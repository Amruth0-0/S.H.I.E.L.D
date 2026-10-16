import { describe, it, expect, afterEach } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';

import UploadResultPanel from '../UploadResultPanel';
import { NativeErrorBanner, NativeWarningBanner } from '../AudioSessionControls';
import type { AudioUploadResult, ModerationEvent } from '../../types';

afterEach(cleanup);

const TS = '2026-10-10T12:07:15Z';

const base: AudioUploadResult = {
  sessionId: 'up-2',
  eventId: '',
  transcript: '',
  emotion: { emotion: 'neutral', confidence: 0.3, timestamp: TS },
  toxicity: { label: 'unknown', confidence: 0, timestamp: TS, isToxic: false },
  severity: 'safe',
  action: 'allow',
  reason: "SER never triggered (peak emotion='neutral', confidence=0.30). No moderation needed.",
  events: [],
  chunksAnalyzed: 11,
  speechChunks: 11,
  durationSec: 3,
};

function event(overrides: Partial<ModerationEvent>): ModerationEvent {
  return {
    id: '1',
    sessionId: 'up-1',
    timestamp: TS,
    emotion: { emotion: 'angry', confidence: 0.91, timestamp: TS },
    toxicity: { label: 'toxic', confidence: 0.88, timestamp: TS, isToxic: true },
    transcript: 'you are an idiot',
    severity: 'mute',
    action: 'mute',
    reason: 'Fusion 0.86 ≥ mute threshold.',
    startSec: 1.25,
    endSec: 2.5,
    ...overrides,
  };
}

describe('UploadResultPanel', () => {
  it('shows a "nothing to moderate" state with the backend reason when no decision was made', () => {
    render(<UploadResultPanel result={base} />);
    expect(screen.getByTestId('upload-result-empty')).toBeTruthy();
    expect(screen.getByText('Nothing to moderate')).toBeTruthy();
    expect(screen.getByText(/SER never triggered/)).toBeTruthy();
    // No empty toxicity card with "unknown" / 0 %.
    expect(screen.queryByText('unknown')).toBeNull();
  });

  it('hints at silent audio when no chunk contained speech', () => {
    render(
      <UploadResultPanel result={{ ...base, speechChunks: 0, reason: 'No speech detected.' }} />,
    );
    expect(screen.getByText(/contains audible speech/)).toBeTruthy();
  });

  it('lists every decision with its time range', () => {
    const events = [
      event({ id: '1' }),
      event({
        id: '2',
        action: 'warn',
        severity: 'warn',
        transcript: 'calm down',
        startSec: 4,
        endSec: 5,
      }),
    ];
    render(
      <UploadResultPanel
        result={{
          ...base,
          events,
          eventId: '1',
          action: 'mute',
          severity: 'mute',
          transcript: 'you are an idiot calm down',
          emotion: events[0].emotion,
          toxicity: events[0].toxicity,
        }}
      />,
    );
    expect(screen.getByText('2 DECISIONS')).toBeTruthy();
    expect(screen.getByText('1.3 s–2.5 s')).toBeTruthy();
    expect(screen.getByText('"calm down"')).toBeTruthy();
  });

  it('renders an emotion label the frontend does not know without "undefined"', () => {
    const e = event({ emotion: { emotion: 'calm' as never, confidence: 0.5, timestamp: TS } });
    render(
      <UploadResultPanel
        result={{
          ...base,
          events: [e],
          emotion: e.emotion,
          toxicity: e.toxicity,
          action: 'mute',
          severity: 'mute',
        }}
      />,
    );
    expect(screen.getByText('calm')).toBeTruthy();
    expect(screen.queryByText(/undefined/)).toBeNull();
  });
});

describe('native audio banners', () => {
  it('shows the shell message and a title for the error code', () => {
    render(
      <NativeErrorBanner
        error={{
          code: 'loopback_unavailable',
          message: 'System audio capture needs a virtual audio device. Install VB-Cable …',
        }}
      />,
    );
    expect(screen.getByRole('alert').textContent).toContain(
      'System audio needs a virtual audio device',
    );
    expect(screen.getByText(/Install VB-Cable/)).toBeTruthy();
  });

  it('adds guidance the message lacks (permission denied)', () => {
    render(
      <NativeErrorBanner
        error={{ code: 'permission_denied', message: 'Microphone permission denied.' }}
      />,
    );
    expect(screen.getByRole('alert').textContent).toMatch(/press Start again/);
  });

  it('shows a non-fatal warning as status, not alert', () => {
    render(
      <NativeWarningBanner
        warning={{
          code: 'loopback_fallback',
          message:
            'Capturing "default" (the default input). Run scripts/setup_virtual_sink.sh up …',
        }}
      />,
    );
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.getByRole('status').textContent).toContain(
      'Capturing your default input, not system audio',
    );
  });
});
