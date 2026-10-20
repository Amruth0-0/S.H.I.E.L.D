import { describe, it, expect, afterEach, beforeAll, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import LiveTranscript from '../LiveTranscript';
import type { TranscriptEvent } from '../../types';

// jsdom has no layout, so no Element.scrollTo.
beforeAll(() => {
  Element.prototype.scrollTo = vi.fn();
});
afterEach(cleanup);

const line = (id: string, text: string, action: TranscriptEvent['action']): TranscriptEvent => ({
  id, sessionId: 's', timestamp: '2026-10-18T12:00:00Z', text, action,
  severity: action === 'allow' ? 'safe' : 'mute', toxicityScore: 0, startSec: 0, endSec: 1,
  startChunkIdx: 0, endChunkIdx: 3, eventId: null, persisted: false, untriggered: false,
});

describe('LiveTranscript', () => {
  it('shows the empty state with its hint', () => {
    render(<LiveTranscript lines={[]} emptyHint="Set PIPELINE_TRANSCRIBE_ALL" />);
    expect(screen.getByText('Nothing transcribed yet')).toBeTruthy();
    expect(screen.getByText('Set PIPELINE_TRANSCRIBE_ALL')).toBeTruthy();
  });

  it('mutes clean lines and labels flagged ones with their action', () => {
    render(
      <LiveTranscript
        lines={[line('a', 'see you at eight', 'allow'), line('b', 'shut up', 'mask'), line('c', '', 'warn')]}
      />,
    );
    const items = screen.getAllByRole('listitem');
    expect(items.map((li) => li.dataset.action)).toEqual(['allow', 'mask', 'warn']);
    expect(items[0].className).toContain('text-white/50');
    expect(items[0].textContent).not.toMatch(/allow/i);
    expect(items[1].textContent).toContain('mask');
    expect(items[2].textContent).toContain('[no words recognised]');
    expect(screen.getByRole('log').getAttribute('aria-label')).toBe('Live transcript, newest last');
  });

  it('marks a partial line as still being spoken', () => {
    render(<LiveTranscript lines={[{ ...line('a', 'you absolute', 'mute'), partial: true }]} />);
    const item = screen.getByRole('listitem');
    expect(item.querySelector('[aria-label="still speaking"]')).toBeTruthy();
    expect(item.querySelector('p')?.className).toContain('italic');
  });
});
