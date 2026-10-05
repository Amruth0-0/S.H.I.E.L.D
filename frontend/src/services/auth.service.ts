/**
 * auth.service.ts
 * ───────────────
 * Authentication service layer.
 *
 * Backend contract (confirmed from auth/routes.py):
 *   POST /auth/register  { username, password }  → { success, user, message }
 *   POST /auth/login     { username, password }  → { success, tokens: { access_token, refresh_token, ... }, user }
 *   POST /auth/refresh   { refresh_token }       → { success, access_token }
 *
 * NOTE: The backend uses "username" (not "email") as the auth identifier.
 */

import { apiJson, setAccessToken } from './http';
import { tokenStorage } from './tokenStorage';

// ── Types ─────────────────────────────────────────────────────────────────────

export interface AuthUser {
  id: number;
  username: string;
  role: string;
  is_active: boolean;
}

interface LoginResponse {
  success: boolean;
  tokens: {
    access_token: string;
    refresh_token: string;
    token_type: string;
    expires_in_minutes: number;
  };
  user: AuthUser;
}

interface RegisterResponse {
  success: boolean;
  user: AuthUser;
  message: string;
}

// ── Auth operations ───────────────────────────────────────────────────────────

/**
 * Log in with username + password.
 * Stores the refresh token and puts the access token in memory.
 * Returns the authenticated user.
 */
export async function login(username: string, password: string): Promise<AuthUser> {
  const data = await apiJson<LoginResponse>(
    '/auth/login',
    { method: 'POST', body: JSON.stringify({ username, password }) },
    { auth: false },
  );
  setAccessToken(data.tokens.access_token);
  tokenStorage.set(data.tokens.refresh_token);
  return data.user;
}

/**
 * Register a new account, then automatically log in.
 */
export async function register(username: string, password: string): Promise<AuthUser> {
  await apiJson<RegisterResponse>(
    '/auth/register',
    { method: 'POST', body: JSON.stringify({ username, password }) },
    { auth: false },
  );
  // Auto-login after successful registration
  return login(username, password);
}

/**
 * Clear stored tokens and in-memory access token.
 */
export function logout(): void {
  setAccessToken(null);
  tokenStorage.clear();
}
