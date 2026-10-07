/**
 * wsAuth.ts
 * ─────────
 * Builds authenticated WebSocket URLs. The backend authenticates WebSockets
 * with the user's JWT access token in the `token` query parameter (browsers
 * cannot set an Authorization header on a WebSocket handshake).
 */

import { getFreshAccessToken } from './http';

const WS_BASE_URL = (import.meta.env.VITE_WS_URL as string | undefined) ?? 'ws://localhost:8000/ws';
const WS_ROOT = WS_BASE_URL.replace(/\/ws\/?.*$/, '');

/**
 * Returns `{WS_ROOT}{path}?token=<access token>`, refreshing the token first
 * if it is about to expire. Returns null when the user is not signed in.
 */
export async function authenticatedWsUrl(path: string): Promise<string | null> {
  const token = await getFreshAccessToken();
  if (!token) return null;
  return `${WS_ROOT}${path}?token=${encodeURIComponent(token)}`;
}
