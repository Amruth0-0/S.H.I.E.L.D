/**
 * http.ts
 * ───────
 * Central HTTP client with:
 *   - In-memory access token
 *   - Single-flight refresh (concurrent 401s share one refresh call)
 *   - Automatic retry after refresh
 *   - Session-expired callback for AuthContext
 *
 * Usage:
 *   import { apiFetch, apiJson, setAccessToken } from './http';
 */

import { tokenStorage } from './tokenStorage';

export const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://localhost:8000';

// ── Token state ───────────────────────────────────────────────────────────────

let _accessToken: string | null = null;
let _refreshing: Promise<string | null> | null = null;
let _onExpired: (() => void) | null = null;

export const setAccessToken = (t: string | null): void => { _accessToken = t; };
export const getAccessToken = (): string | null => _accessToken;
export const setSessionExpiredHandler = (fn: () => void): void => { _onExpired = fn; };

// ── Error class ───────────────────────────────────────────────────────────────

export class ApiError extends Error {
  public readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = 'ApiError';
  }
}

async function parseError(res: Response): Promise<ApiError> {
  let msg = res.statusText || `HTTP ${res.status}`;
  try {
    const body = await res.json();
    if (typeof body?.detail === 'string') msg = body.detail;
    else if (typeof body?.detail === 'object') msg = JSON.stringify(body.detail);
    else if (typeof body?.message === 'string') msg = body.message;
  } catch { /* non-JSON body */ }
  return new ApiError(res.status, msg);
}

// ── Refresh logic ─────────────────────────────────────────────────────────────

async function doRefresh(): Promise<string | null> {
  const rt = tokenStorage.get();
  if (!rt) return null;

  try {
    const res = await fetch(`${BASE}/auth/refresh`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ refresh_token: rt }),
    });
    if (!res.ok) {
      tokenStorage.clear();
      _accessToken = null;
      return null;
    }
    const data = await res.json();
    _accessToken = data.access_token;
    // Handle rotation if backend ever starts returning a new refresh token
    if (data.refresh_token) tokenStorage.set(data.refresh_token);
    return _accessToken;
  } catch {
    return null;
  }
}

/**
 * Single-flight refresh guard.
 * Multiple concurrent callers (React StrictMode double-invocation, parallel requests)
 * will all await the same in-flight Promise, preventing double-refresh with token rotation.
 */
export function refreshAccessToken(): Promise<string | null> {
  if (!_refreshing) {
    _refreshing = doRefresh().finally(() => { _refreshing = null; });
  }
  return _refreshing;
}

/**
 * Pre-flight token freshness check for WebSocket connections.
 * WebSockets cannot retry a 401, so we refresh before opening the socket.
 */
export async function getFreshAccessToken(): Promise<string | null> {
  const t = _accessToken;
  if (t) {
    try {
      // Decode exp from JWT payload (base64url)
      const payloadB64 = t.split('.')[1]?.replace(/-/g, '+').replace(/_/g, '/');
      if (payloadB64) {
        const { exp } = JSON.parse(atob(payloadB64)) as { exp?: number };
        if (exp && exp * 1000 - Date.now() > 30_000) return t; // still fresh
      }
    } catch { /* fall through to refresh */ }
  }
  return refreshAccessToken();
}

// ── Core fetch ────────────────────────────────────────────────────────────────

function buildHeaders(init: RequestInit, auth: boolean): HeadersInit {
  const isFormData = init.body instanceof FormData || init.body instanceof URLSearchParams;
  return {
    ...(!isFormData && init.body ? { 'Content-Type': 'application/json' } : {}),
    ...(auth && _accessToken ? { Authorization: `Bearer ${_accessToken}` } : {}),
    ...(init.headers ?? {}),
  };
}

/**
 * Authenticated fetch with automatic 401 → refresh → retry.
 *
 * @param path   Path relative to VITE_API_BASE_URL, e.g. '/auth/login'
 * @param init   Standard RequestInit (body, method, headers, …)
 * @param opts   { auth: false } to skip Bearer header (e.g. login, register)
 */
export async function apiFetch(
  path: string,
  init: RequestInit = {},
  opts: { auth?: boolean } = {},
): Promise<Response> {
  const auth = opts.auth ?? true;

  const send = () =>
    fetch(`${BASE}${path}`, { ...init, headers: buildHeaders(init, auth) });

  let res = await send();

  if (res.status === 401 && auth) {
    const fresh = await refreshAccessToken();
    if (!fresh) {
      _onExpired?.();
      throw new ApiError(401, 'Session expired. Please sign in again.');
    }
    res = await send(); // retry once with fresh token
  }

  if (!res.ok) throw await parseError(res);
  return res;
}

export async function apiJson<T>(
  path: string,
  init?: RequestInit,
  opts?: { auth?: boolean },
): Promise<T> {
  return (await apiFetch(path, init, opts)).json() as Promise<T>;
}
