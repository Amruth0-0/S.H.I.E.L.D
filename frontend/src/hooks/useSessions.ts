import { useCallback, useEffect, useState } from 'react';
import { sessionApi } from '../services/api.service';
import type { Session } from '../types';

/**
 * useSessions
 *
 * Manages session CRUD operations via the REST API.
 * Exposes the active session and a list of all sessions.
 *
 * The list is loaded only while `enabled` (the user is signed in): loading
 * it before sign-in only produces a 401 that would linger as a stale
 * "Session expired" error after a successful login.
 */
export function useSessions(enabled = true) {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [activeSession, setActiveSession] = useState<Session | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // ─── Fetch all sessions ────────────────────────────────────────────────────

  const fetchSessions = useCallback(async () => {
    setIsLoading(true);
    setError(null);

    const result = await sessionApi.list();
    setIsLoading(false);

    if (result.success) {
      // sessionApi normalises GET /sessions ({ count, sessions }) to Session[].
      const sessionsList = result.data;
      setSessions(sessionsList);
      const active = sessionsList.find((s) => s.status === 'active') ?? null;
      setActiveSession(active);
    } else {
      setError(result.error.message);
    }
  }, []);

  useEffect(() => {
    if (enabled) {
      void fetchSessions();
    } else {
      setSessions([]);
      setActiveSession(null);
      setError(null);
    }
  }, [enabled, fetchSessions]);

  // ─── Start session ────────────────────────────────────────────────────────

  /** Resolves true when the session exists; on failure `error` says why. */
  const startSession = useCallback(async (): Promise<boolean> => {
    setIsLoading(true);
    setError(null);

    const result = await sessionApi.create();
    setIsLoading(false);

    if (result.success) {
      setActiveSession(result.data);
      setSessions((prev) => [result.data, ...prev]);
      return true;
    }
    setError(`Could not start a session: ${result.error.message}`);
    return false;
  }, []);

  // ─── End session ──────────────────────────────────────────────────────────

  const endSession = useCallback(async (id: string) => {
    setIsLoading(true);
    setError(null);

    const result = await sessionApi.end(id);
    setIsLoading(false);

    if (result.success) {
      setActiveSession(null);
      setSessions((prev) =>
        prev.map((s) => (s.id === id ? { ...s, status: 'inactive' } : s)),
      );
    } else {
      setError(result.error.message);
    }
  }, []);

  return {
    sessions,
    activeSession,
    isLoading,
    error,
    startSession,
    endSession,
    refresh: fetchSessions,
  };
}
