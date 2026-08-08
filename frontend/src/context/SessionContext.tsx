import React, { createContext, useContext } from 'react';

import { useSessions } from '../hooks/useSessions';
import type { Session } from '../types';

interface SessionContextValue {
  sessions: Session[];
  activeSession: Session | null;
  isLoading: boolean;
  error: string | null;
  startSession: () => Promise<void>;
  endSession: (id: string) => Promise<void>;
  refresh: () => Promise<void>;
}

const SessionContext = createContext<SessionContextValue | null>(null);

export function SessionProvider({ children }: { children: React.ReactNode }) {
  const { sessions, activeSession, isLoading, error, startSession, endSession, refresh } =
    useSessions();

  return (
    <SessionContext.Provider
      value={{ sessions, activeSession, isLoading, error, startSession, endSession, refresh }}
    >
      {children}
    </SessionContext.Provider>
  );
}

export function useSessionContext(): SessionContextValue {
  const context = useContext(SessionContext);
  if (!context) {
    throw new Error('useSessionContext must be used inside <SessionProvider>');
  }
  return context;
}
