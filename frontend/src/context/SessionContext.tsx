import React, { createContext, useContext, useCallback } from 'react';

import { useAuth } from './AuthContext';
import { useSessions } from '../hooks/useSessions';
import { wsService } from '../services/websocket.service';
import { authenticatedWsUrl } from '../services/wsAuth';
import type { Session } from '../types';

interface SessionContextValue {
  sessions: Session[];
  activeSession: Session | null;
  isLoading: boolean;
  error: string | null;
  /** Resolves true when the session exists; never start capture on false. */
  startSession: () => Promise<boolean>;
  endSession: (id: string) => Promise<void>;
  refresh: () => Promise<void>;
}

const SessionContext = createContext<SessionContextValue | null>(null);

export function SessionProvider({ children }: { children: React.ReactNode }) {
  const { status: authStatus } = useAuth();
  const { sessions, activeSession, isLoading, error, startSession: _startSession, endSession: _endSession, refresh } =
    useSessions(authStatus === 'authenticated');

  // useSessions.startSession sets activeSession; the effect below then moves
  // the WebSocket to the session-scoped audio endpoint.
  const startSession = _startSession;

  /**
   * Reconnects to the session-scoped WS endpoint when activeSession becomes
   * available. This effect is the proper place to do it because React state
   * has settled by the time the effect fires. Both endpoints require the
   * user's JWT, so nothing connects until the user is authenticated.
   */
  React.useEffect(() => {
    if (authStatus !== 'authenticated') return;
    let cancelled = false;
    // Session-scoped audio endpoint, or the generic control channel when no session is active
    const path = activeSession ? `/ws/audio/${activeSession.id}` : '/ws';
    // Retries rebuild the URL: the access token in it expires (60 min).
    const refreshUrl = () => authenticatedWsUrl(path);
    void refreshUrl().then((url) => {
      if (cancelled || !url) return;
      if (activeSession) wsService.reconnect(url, refreshUrl);
      else wsService.connect({ url, refreshUrl });
    });
    return () => { cancelled = true; };
  }, [activeSession?.id, authStatus]); // eslint-disable-line react-hooks/exhaustive-deps

  /**
   * Wraps useSessions.endSession to also disconnect binary audio streaming.
   */
  const endSession = useCallback(async (id: string) => {
    await _endSession(id);
  }, [_endSession]);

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

