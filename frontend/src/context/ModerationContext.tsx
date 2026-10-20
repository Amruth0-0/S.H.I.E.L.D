import React, { createContext, useContext, useMemo } from 'react';
import { useOnSignOut } from './AuthContext';
import { useModerationEvents } from '../hooks/useModerationEvents';
import { useLiveTranscript } from '../hooks/useLiveTranscript';
import type { ModerationEvent, ModerationStats, TranscriptEvent } from '../types';

interface ModerationContextValue {
  events: ModerationEvent[];
  stats: ModerationStats;
  latestEvent: ModerationEvent | null;
  clearEvents: () => void;
  addEvents: (events: ModerationEvent[]) => void;
  /** Live transcript lines (D22), oldest first; clean ones are never stored by default. */
  transcript: TranscriptEvent[];
  clearTranscript: () => void;
}

const ModerationContext = createContext<ModerationContextValue | null>(null);

export function ModerationProvider({ children }: { children: React.ReactNode }) {
  const { events, stats, latestEvent, clearEvents, addEvents } = useModerationEvents();
  const { lines: transcript, clearLines: clearTranscript } = useLiveTranscript();
  // Transcripts belong to the user who saw them.
  useOnSignOut(clearEvents);
  useOnSignOut(clearTranscript);

  const value = useMemo(
    () => ({ events, stats, latestEvent, clearEvents, addEvents, transcript, clearTranscript }),
    [events, stats, latestEvent, clearEvents, addEvents, transcript, clearTranscript],
  );

  return (
    <ModerationContext.Provider value={value}>
      {children}
    </ModerationContext.Provider>
  );
}

export function useModerationContext(): ModerationContextValue {
  const context = useContext(ModerationContext);
  if (!context) {
    throw new Error('useModerationContext must be used inside <ModerationProvider>');
  }
  return context;
}
