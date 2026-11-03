import axios from 'axios';
import type { ApiResponse, Session, ModerationEvent, AudioUploadResult } from '../types';
import {
  ApiError,
  UNREACHABLE_MESSAGE,
  apiFetch,
  errorMessageFor,
  getAccessToken,
  refreshAccessToken,
} from './http';

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000';

// ─── Helpers ─────────────────────────────────────────────────────────────────

/** Authenticated request (Bearer token + refresh-on-401 via apiFetch). */
async function request<T>(
  path: string,
  options?: RequestInit,
  map: (raw: unknown) => T = (raw) => raw as T,
): Promise<ApiResponse<T>> {
  try {
    const response = await apiFetch(path, options);
    const data = await response.json();
    return { success: true, data: map(data) };
  } catch (err) {
    if (err instanceof ApiError) {
      return { success: false, error: { message: err.message, code: String(err.status) } };
    }
    return { success: false, error: { message: UNREACHABLE_MESSAGE } };
  }
}

// ─── Session shape ───────────────────────────────────────────────────────────

/**
 * The /sessions endpoints (backend/controllers/status.py) return snake_case live
 * stats — `session_id`, `created_at`, `is_active`, no event counts — while
 * the UI uses `Session`. Missing counts are 0; a missing start time is
 * derived from `duration_seconds` (live list) or left as now.
 */
export function normaliseSession(raw: unknown, now: Date = new Date()): Session {
  const r = (raw ?? {}) as Record<string, unknown>;
  const id = String(r.id ?? r.session_id ?? '');
  const active =
    r.status === 'active' || r.status === 'flagged'
      ? true
      : r.status === 'inactive'
        ? false
        : Boolean(r.is_active ?? true);
  const startedAt =
    (typeof r.startedAt === 'string' && r.startedAt) ||
    (typeof r.created_at === 'string' && r.created_at) ||
    (typeof r.duration_seconds === 'number'
      ? new Date(now.getTime() - r.duration_seconds * 1000).toISOString()
      : now.toISOString());
  const endedAt =
    (typeof r.endedAt === 'string' && r.endedAt) ||
    (typeof r.ended_at === 'string' && r.ended_at) ||
    undefined;
  return {
    id,
    status: r.status === 'flagged' ? 'flagged' : active ? 'active' : 'inactive',
    startedAt,
    endedAt,
    eventCount: Number(r.eventCount ?? 0) || 0,
    flaggedCount: Number(r.flaggedCount ?? 0) || 0,
  };
}

function normaliseSessionList(raw: unknown): Session[] {
  const list = Array.isArray(raw)
    ? raw
    : Array.isArray((raw as { sessions?: unknown })?.sessions)
      ? (raw as { sessions: unknown[] }).sessions
      : [];
  return list.map((s) => normaliseSession(s));
}

// ─── Health API ───────────────────────────────────────────────────────────────

export const healthApi = {
  /** Check backend availability. Returns latency in ms on success. */
  async check(): Promise<ApiResponse<{ status: string; latencyMs: number }>> {
    const start = Date.now();
    try {
      const response = await fetch(`${BASE_URL}/health`, { method: 'GET' });
      const latencyMs = Date.now() - start;
      if (!response.ok) {
        return { success: false, error: { message: `Backend at ${BASE_URL} returned HTTP ${response.status}.` } };
      }
      const data = await response.json();
      return { success: true, data: { ...data, latencyMs } };
    } catch {
      return { success: false, error: { message: UNREACHABLE_MESSAGE } };
    }
  },
};

// ─── Session API ─────────────────────────────────────────────────────────────

export const sessionApi = {
  /** The caller's live sessions (GET /sessions → { count, sessions }). */
  list(): Promise<ApiResponse<Session[]>> {
    return request('/sessions', undefined, normaliseSessionList);
  },

  /** Get a single session by ID */
  get(id: string): Promise<ApiResponse<Session>> {
    return request(`/sessions/${encodeURIComponent(id)}`, undefined, (raw) => normaliseSession(raw));
  },

  /** Start a new moderation session */
  create(): Promise<ApiResponse<Session>> {
    return request('/sessions', { method: 'POST' }, (raw) => normaliseSession(raw));
  },

  /** End an active session */
  end(id: string): Promise<ApiResponse<void>> {
    return request<void>(`/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },
};

// ─── Events API ───────────────────────────────────────────────────────────────

export const eventsApi = {
  /** Persisted moderation events for a session, oldest first (GET /sessions/{id}/events). */
  list(sessionId: string): Promise<ApiResponse<ModerationEvent[]>> {
    return request<ModerationEvent[]>(`/sessions/${encodeURIComponent(sessionId)}/events`);
  },
};

// ─── Moderation API (file upload) ────────────────────────────────────────────

export const moderationApi = {
  /**
   * Upload an audio file for moderation.
   *
   * Uses axios so we can report upload progress via onProgress.
   *
   * Backend endpoint: POST /sessions/{sessionId}/analyze
   * Body: the raw file (WAV / FLAC / MP3, or raw 16 kHz mono s16le PCM as
   * application/octet-stream). The session is created (owned by the caller)
   * if it does not exist yet.
   */
  async uploadFile(
    sessionId: string,
    file: File,
    onProgress?: (percentComplete: number) => void,
  ): Promise<ApiResponse<AudioUploadResult>> {
    const send = () =>
      axios.post<AudioUploadResult>(
        `${BASE_URL}/sessions/${encodeURIComponent(sessionId)}/analyze`,
        file,
        {
          headers: {
            'Content-Type': uploadContentType(file),
            ...(getAccessToken() ? { Authorization: `Bearer ${getAccessToken()}` } : {}),
          },
          onUploadProgress: (event) => {
            if (event.total && onProgress) {
              onProgress(Math.round((event.loaded / event.total) * 100));
            }
          },
        },
      );
    try {
      let response;
      try {
        response = await send();
      } catch (err) {
        // Same refresh-on-401 as apiFetch: an expired access token must not
        // fail an upload while the refresh token is still valid.
        if (!(axios.isAxiosError(err) && err.response?.status === 401)) throw err;
        if (!(await refreshAccessToken())) throw err;
        onProgress?.(0);
        response = await send();
      }
      return { success: true, data: normaliseUploadResult(response.data) };
    } catch (err) {
      return { success: false, error: { message: uploadErrorMessage(err) } };
    }
  },

  /**
   * Submit plain text for moderation (manual test input on the Console page).
   *
   * Backend endpoint: POST /sessions/{sessionId}/analyze-text
   * Body: { text: string } — toxicity model + text-only decision rules;
   * the decision is persisted to the session.
   */
  async analyzeText(
    sessionId: string,
    text: string,
  ): Promise<ApiResponse<AudioUploadResult>> {
    return request<AudioUploadResult>(`/sessions/${encodeURIComponent(sessionId)}/analyze-text`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
  },
};

// ─── Upload helpers ──────────────────────────────────────────────────────────

const EXTENSION_TYPES: Record<string, string> = {
  wav: 'audio/wav',
  mp3: 'audio/mpeg',
  flac: 'audio/flac',
  pcm: 'application/octet-stream',
  raw: 'application/octet-stream',
};

/** The browser's MIME type, else one from the extension (some OSes report ''). */
export function uploadContentType(file: Pick<File, 'name' | 'type'>): string {
  if (file.type) return file.type;
  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  return EXTENSION_TYPES[ext] ?? 'application/octet-stream';
}

/** User-facing message for a failed POST /sessions/{id}/analyze. */
export function uploadErrorMessage(err: unknown): string {
  if (!axios.isAxiosError(err)) return 'Unexpected error during upload.';
  const status = err.response?.status;
  if (status === undefined) return UNREACHABLE_MESSAGE;
  const detail = errorMessageFor(status, err.response?.data);
  switch (status) {
    case 401:
      return 'Your session expired. Sign in again, then retry the upload.';
    case 413:
      return `${detail} Trim the file to under 2 minutes / 25 MB and try again.`;
    case 415:
      return detail;
    case 503:
      return `${detail} The backend is running without its moderation models — see backend/README.md (scripts/fetch_models.sh).`;
    default:
      return detail;
  }
}

/** Fills optional fields so the result view never sees `undefined` lists or counts. */
export function normaliseUploadResult(raw: AudioUploadResult): AudioUploadResult {
  return {
    ...raw,
    reason: raw.reason ?? '',
    events: Array.isArray(raw.events) ? raw.events : [],
    chunksAnalyzed: raw.chunksAnalyzed ?? 0,
    speechChunks: raw.speechChunks ?? 0,
    durationSec: raw.durationSec ?? 0,
  };
}
