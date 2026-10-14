/**
 * AuthContext.tsx
 * ───────────────
 * Global authentication state.
 *
 * Bootstrap flow:
 *   1. On mount, attempt a silent refresh using the stored refresh token.
 *   2. If successful → authenticated, user info decoded from token payload.
 *   3. If no token / refresh fails → unauthenticated (lands on /login).
 *
 * StrictMode safety:
 *   The bootstrap promise is stored in a module-level variable so React's
 *   double-mount in dev mode does not trigger two refresh calls.
 */

import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import {
  login as _login,
  register as _register,
  logout as _logout,
  type AuthUser,
} from '../services/auth.service';
import { refreshAccessToken, setSessionExpiredHandler, getAccessToken } from '../services/http';
import { tokenStorage } from '../services/tokenStorage';
import { wsService } from '../services/websocket.service';

// ── Types ─────────────────────────────────────────────────────────────────────

type AuthStatus = 'loading' | 'authenticated' | 'unauthenticated';

interface AuthContextValue {
  status: AuthStatus;
  user: AuthUser | null;
  /** Non-null when the session expired mid-use — display on login page */
  notice: string | null;
  login(username: string, password: string): Promise<void>;
  register(username: string, password: string): Promise<void>;
  logout(): void;
}

// ── Module-level bootstrap guard (StrictMode safe) ────────────────────────────

let bootP: Promise<string | null> | null = null;

function getBootstrap(): Promise<string | null> {
  if (!bootP) {
    bootP = tokenStorage.get()
      ? refreshAccessToken()
      : Promise.resolve(null);
  }
  return bootP;
}

// ── Context ───────────────────────────────────────────────────────────────────

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>('loading');
  const [user, setUser] = useState<AuthUser | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Decode basic user info from the access token JWT payload (no extra round-trip)
  const hydrateUserFromToken = useCallback((): AuthUser | null => {
    const token = getAccessToken();
    if (!token) return null;
    try {
      const b64 = token.split('.')[1]?.replace(/-/g, '+').replace(/_/g, '/');
      if (!b64) return null;
      const payload = JSON.parse(atob(b64)) as {
        sub: string; username: string; role: string;
      };
      return {
        id: Number(payload.sub),
        username: payload.username,
        role: payload.role,
        is_active: true,
      };
    } catch {
      return null;
    }
  }, []);

  // ── Bootstrap ──────────────────────────────────────────────────────────────

  const booted = useRef(false);

  useEffect(() => {
    if (booted.current) return;
    booted.current = true;

    getBootstrap().then((token) => {
      if (token) {
        const u = hydrateUserFromToken();
        setUser(u);
        setStatus('authenticated');
      } else {
        setStatus('unauthenticated');
      }
    });
  }, [hydrateUserFromToken]);

  // ── Session-expired handler ────────────────────────────────────────────────

  useEffect(() => {
    setSessionExpiredHandler(() => {
      wsService.disconnect();
      setUser(null);
      setStatus('unauthenticated');
      setNotice('Your session expired. Please sign in again.');
    });
  }, []);

  // ── Auth operations ────────────────────────────────────────────────────────

  const login = useCallback(async (username: string, password: string) => {
    const u = await _login(username, password);
    setUser(u);
    setNotice(null);
    setStatus('authenticated');
  }, []);

  const register = useCallback(async (username: string, password: string) => {
    const u = await _register(username, password);
    setUser(u);
    setNotice(null);
    setStatus('authenticated');
  }, []);

  const logout = useCallback(() => {
    _logout();
    wsService.disconnect();
    bootP = null; // reset bootstrap so next login works
    setUser(null);
    setStatus('unauthenticated');
    setNotice(null);
  }, []);

  return (
    <AuthContext.Provider value={{ status, user, notice, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside <AuthProvider>');
  return ctx;
}

/**
 * Run `onSignOut` when a signed-in user signs out or their session expires
 * (authenticated → unauthenticated), e.g. to drop the previous user's
 * transcripts before someone else signs in on the same machine.
 */
export function useOnSignOut(onSignOut: () => void): void {
  const { status } = useAuth();
  const previous = useRef(status);
  const callback = useRef(onSignOut);
  callback.current = onSignOut;

  useEffect(() => {
    if (previous.current === 'authenticated' && status === 'unauthenticated') callback.current();
    previous.current = status;
  }, [status]);
}
