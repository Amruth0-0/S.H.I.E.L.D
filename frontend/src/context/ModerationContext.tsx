import React, { createContext, useContext } from 'react';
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

  return (
    <ModerationContext.Provider value={{ events, stats, latestEvent, clearEvents, addEvents }}>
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
