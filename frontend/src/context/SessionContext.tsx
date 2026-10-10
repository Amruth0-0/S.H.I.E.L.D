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
  startSession: () => Promise<void>;
  endSession: (id: string) => Promise<void>;
  refresh: () => Promise<void>;
}

const SessionContext = createContext<SessionContextValue | null>(null);

export function SessionProvider({ children }: { children: React.ReactNode }) {
  const { status: authStatus } = useAuth();
  const { sessions, activeSession, isLoading, error, startSession: _startSession, endSession: _endSession, refresh } =
    useSessions(authStatus === 'authenticated');

  /**
   * Wraps useSessions.startSession to also reconnect the WebSocket to the
   * session-scoped audio endpoint: /ws/audio/{sessionId}?token=<JWT access token>
   */
  const startSession = useCallback(async () => {
    await _startSession();
    // After _startSession resolves, activeSession is updated asynchronously via
    // React state. We read the pending session ID from the sessions hook
    // by observing the hook return value on next render. Instead, the
    // useSessions hook exposes the new session via activeSession after the call.
    // We use a brief microtask delay to allow state to flush before reconnecting.
    queueMicrotask(() => {
      // activeSession may still be null at this point; the reconnect will
      // happen when the component re-renders. For the demo-mode path the WS
      // is not used for binary streaming, so a no-op is safe.
    });
  }, [_startSession]);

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
    void authenticatedWsUrl(path).then((url) => {
      if (cancelled || !url) return;
      if (activeSession) wsService.reconnect(url);
      else wsService.connect({ url });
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

