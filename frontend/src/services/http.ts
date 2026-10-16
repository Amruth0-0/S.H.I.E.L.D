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

/** Shown when the backend cannot be reached at all (status 0). */
export const UNREACHABLE_MESSAGE = `Backend unreachable at ${BASE}. Start the FastAPI server and try again.`;

export class ApiError extends Error {
  public readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = 'ApiError';
  }
}

/**
 * User-facing message for a failed request: FastAPI's `detail` (a string, or
 * a list of validation errors for 422) when present, else a status-specific
 * hint. `body` is the parsed JSON body, or undefined for a non-JSON body.
 */
export function errorMessageFor(status: number, body?: unknown): string {
  const b = body as { detail?: unknown; message?: unknown } | undefined;
  const detail = b?.detail;
  if (typeof detail === 'string' && detail) return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    return detail
      .map((d) => (typeof d?.msg === 'string' ? d.msg : JSON.stringify(d)))
      .join('; ');
  }
  if (typeof b?.message === 'string' && b.message) return b.message;
  if (status === 401) return 'Session expired. Please sign in again.';
  if (status === 403) return 'You do not have permission to do that.';
  if (status === 404) return 'Not found.';
  if (status === 413) return 'Upload too large.';
  if (status >= 500) return `Server error (HTTP ${status}). Check the backend log for details.`;
  return `Request failed (HTTP ${status}).`;
}

async function parseError(res: Response): Promise<ApiError> {
  let body: unknown;
  try {
    body = await res.json();
  } catch { /* non-JSON body, e.g. a bare 500 */ }
  return new ApiError(res.status, errorMessageFor(res.status, body));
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

  const send = async () => {
    try {
      return await fetch(`${BASE}${path}`, { ...init, headers: buildHeaders(init, auth) });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') throw err;
      throw new ApiError(0, UNREACHABLE_MESSAGE);
    }
  };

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
