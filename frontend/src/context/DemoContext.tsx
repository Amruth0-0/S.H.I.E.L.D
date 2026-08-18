/**
 * DemoContext.tsx
 *
 * Provides demo mode state to the entire application.
 *
 * When demo mode is active, the app simulates the full moderation
 * pipeline without requiring the FastAPI backend or Tauri shell.
 * Components can check `isDemoMode` to adapt their behavior
 * (e.g., skip real API calls, show demo indicators).
 */

import React, { createContext, useCallback, useContext, useState } from 'react';
import {
  startDemo as startDemoService,
  stopDemo as stopDemoService,
  pauseDemo as pauseDemoService,
  resumeDemo as resumeDemoService,
} from '../services/demo.service';

interface DemoContextValue {
  /** Whether the app is currently in demo mode */
  isDemoMode: boolean;
  /** The simulated session ID (null when not in demo mode) */
  demoSessionId: string | null;
  /** Activate demo mode — starts the simulated session */
  startDemo: () => void;
  /** Deactivate demo mode — cleans up all simulated state */
  stopDemo: () => void;
  /** Pause the demo event stream (session stays "active") */
  pauseDemo: () => void;
  /** Resume after pause */
  resumeDemo: () => void;
}

const DemoContext = createContext<DemoContextValue | null>(null);

export function DemoProvider({ children }: { children: React.ReactNode }) {
  const [isDemoMode, setIsDemoMode] = useState(false);
  const [demoSessionId, setDemoSessionId] = useState<string | null>(null);

  const startDemo = useCallback(() => {
    const sessionId = startDemoService();
    setDemoSessionId(sessionId);
    setIsDemoMode(true);
  }, []);

  const stopDemo = useCallback(() => {
    stopDemoService();
    setDemoSessionId(null);
    setIsDemoMode(false);
  }, []);

  const pauseDemo = useCallback(() => {
    pauseDemoService();
  }, []);

  const resumeDemo = useCallback(() => {
    resumeDemoService();
  }, []);

  return (
    <DemoContext.Provider
      value={{ isDemoMode, demoSessionId, startDemo, stopDemo, pauseDemo, resumeDemo }}
    >
      {children}
    </DemoContext.Provider>
  );
}

export function useDemoContext(): DemoContextValue {
  const context = useContext(DemoContext);
  if (!context) {
    throw new Error('useDemoContext must be used inside <DemoProvider>');
  }
  return context;
}
