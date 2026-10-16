import React, { createContext, useContext, useMemo } from 'react';
import { useOnSignOut } from './AuthContext';
import { useModerationEvents } from '../hooks/useModerationEvents';
import type { ModerationEvent, ModerationStats } from '../types';

interface ModerationContextValue {
  events: ModerationEvent[];
  stats: ModerationStats;
  latestEvent: ModerationEvent | null;
  clearEvents: () => void;
  addEvents: (events: ModerationEvent[]) => void;
}

const ModerationContext = createContext<ModerationContextValue | null>(null);

export function ModerationProvider({ children }: { children: React.ReactNode }) {
  const { events, stats, latestEvent, clearEvents, addEvents } = useModerationEvents();
  // Transcripts belong to the user who saw them.
  useOnSignOut(clearEvents);

  const value = useMemo(
    () => ({ events, stats, latestEvent, clearEvents, addEvents }),
    [events, stats, latestEvent, clearEvents, addEvents],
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
