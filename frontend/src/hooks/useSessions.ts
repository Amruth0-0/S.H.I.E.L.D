import { useCallback, useEffect, useState } from 'react';
import { sessionApi } from '../services/api.service';
import type { Session } from '../types';

/**
 * useSessions
 *
 * Manages session CRUD operations via the REST API.
 * Exposes the active session and a list of all sessions.
 */
export function useSessions() {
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
      const rawData = result.data as any;
      const sessionsList: Session[] = Array.isArray(rawData)
        ? rawData
        : Array.isArray(rawData?.sessions)
          ? rawData.sessions
          : [];
      setSessions(sessionsList);
      const active = sessionsList.find((s) => s.status === 'active' || (s as any).is_active) ?? null;
      setActiveSession(active);
    } else {
      setError(result.error.message);
    }
  }, []);

  useEffect(() => {
    fetchSessions();
  }, [fetchSessions]);

  // ─── Start session ────────────────────────────────────────────────────────

  const startSession = useCallback(async () => {
    setIsLoading(true);
    setError(null);

    const result = await sessionApi.create();
    setIsLoading(false);

    if (result.success) {
      setActiveSession(result.data);
      setSessions((prev) => [result.data, ...prev]);
    } else {
      setError(result.error.message);
    }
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
