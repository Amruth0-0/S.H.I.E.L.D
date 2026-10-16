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

import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import {
  startDemo as startDemoService,
  stopDemo as stopDemoService,
  pauseDemo as pauseDemoService,
  resumeDemo as resumeDemoService,
} from '../services/demo.service';
import { useOnSignOut } from './AuthContext';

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

// Survives a reload (Ctrl+R) of the tab; a new window starts without demo.
const STORAGE_KEY = 'shield_demo';

function savedDemoFlag(): boolean {
  try {
    return sessionStorage.getItem(STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function saveDemoFlag(on: boolean): void {
  try {
    if (on) sessionStorage.setItem(STORAGE_KEY, '1');
    else sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    // storage blocked: demo just won't survive a reload
  }
}

export function DemoProvider({ children }: { children: React.ReactNode }) {
  // Read synchronously so the route guard sees demo mode on the first render.
  const [isDemoMode, setIsDemoMode] = useState(savedDemoFlag);
  const [demoSessionId, setDemoSessionId] = useState<string | null>(null);

  const startDemo = useCallback(() => {
    const sessionId = startDemoService();
    setDemoSessionId(sessionId);
    setIsDemoMode(true);
    saveDemoFlag(true);
  }, []);

  const stopDemo = useCallback(() => {
    stopDemoService();
    setDemoSessionId(null);
    setIsDemoMode(false);
    saveDemoFlag(false);
  }, []);

  // A signed-in user's demo ends with their session (a guest demo is unaffected).
  useOnSignOut(stopDemo);

  // Restarted after a reload: the scripted conversation begins again.
  useEffect(() => {
    if (savedDemoFlag()) setDemoSessionId(startDemoService());
    return () => stopDemoService();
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
