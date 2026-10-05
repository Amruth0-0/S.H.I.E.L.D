/**
 * tokenStorage.ts
 * ───────────────
 * Persistent storage for the JWT refresh token.
 *
 * Storage strategy:
 *   - In Tauri context: localStorage (encrypted OS store via plugin-store
 *     would be ideal but requires Cargo changes; localStorage is acceptable
 *     for a desktop app since it's sandboxed to the app origin).
 *   - In browser dev: sessionStorage (cleared on tab close).
 *
 * Only the REFRESH token is persisted. The access token lives in memory only.
 */

const STORAGE_KEY = 'shield_rt';

const inTauri = (): boolean =>
  typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;

export const tokenStorage = {
  get(): string | null {
    try {
      // Tauri desktop: use localStorage (persists across restarts)
      if (inTauri()) return localStorage.getItem(STORAGE_KEY);
      // Browser dev mode: sessionStorage (cleared on tab close)
      return sessionStorage.getItem(STORAGE_KEY);
    } catch {
      return null;
    }
  },

  set(value: string): void {
    try {
      if (inTauri()) {
        localStorage.setItem(STORAGE_KEY, value);
      } else {
        sessionStorage.setItem(STORAGE_KEY, value);
      }
    } catch {
      // Storage quota exceeded or private browsing — silently fail
    }
  },

  clear(): void {
    try {
      localStorage.removeItem(STORAGE_KEY);
      sessionStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
  },
};
