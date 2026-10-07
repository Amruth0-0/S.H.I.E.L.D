import axios from 'axios';
import type { ApiResponse, Session, ModerationEvent, AudioUploadResult } from '../types';
import { ApiError, apiFetch, getAccessToken } from './http';

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000';

// ─── Helpers ─────────────────────────────────────────────────────────────────

/** Authenticated request (Bearer token + refresh-on-401 via apiFetch). */
async function request<T>(
  path: string,
  options?: RequestInit,
): Promise<ApiResponse<T>> {
  try {
    const response = await apiFetch(path, options);
    const data = await response.json();
    return { success: true, data };
  } catch (err) {
    if (err instanceof ApiError) {
      return { success: false, error: { message: err.message } };
    }
    return {
      success: false,
      error: { message: 'Network error — could not reach the server.' },
    };
  }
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
        return { success: false, error: { message: 'Backend returned non-2xx status.' } };
      }
      const data = await response.json();
      return { success: true, data: { ...data, latencyMs } };
    } catch {
      return { success: false, error: { message: 'Backend unreachable.' } };
    }
  },
};

// ─── Session API ─────────────────────────────────────────────────────────────

export const sessionApi = {
  /** List all sessions */
  list(): Promise<ApiResponse<Session[]>> {
    return request<Session[]>('/sessions');
  },

  /** Get a single session by ID */
  get(id: string): Promise<ApiResponse<Session>> {
    return request<Session>(`/sessions/${id}`);
  },

  /** Start a new moderation session */
  create(): Promise<ApiResponse<Session>> {
    return request<Session>('/sessions', { method: 'POST' });
  },

  /** End an active session */
  end(id: string): Promise<ApiResponse<void>> {
    return request<void>(`/sessions/${id}`, { method: 'DELETE' });
  },
};

// ─── Events API ───────────────────────────────────────────────────────────────

export const eventsApi = {
  /** Get historical moderation events for a session */
  list(sessionId: string): Promise<ApiResponse<ModerationEvent[]>> {
    return request<ModerationEvent[]>(`/sessions/${sessionId}/events`);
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
   * Content-Type: multipart/form-data
   */
  async uploadFile(
    sessionId: string,
    file: File,
    onProgress?: (percentComplete: number) => void,
  ): Promise<ApiResponse<AudioUploadResult>> {
    const formData = new FormData();
    formData.append('audio', file);

    try {
      const response = await axios.post<AudioUploadResult>(
        `${BASE_URL}/sessions/${sessionId}/analyze`,
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data',
            ...(getAccessToken() ? { Authorization: `Bearer ${getAccessToken()}` } : {}),
          },
          onUploadProgress: (event) => {
            if (event.total && onProgress) {
              onProgress(Math.round((event.loaded / event.total) * 100));
            }
          },
        },
      );
      return { success: true, data: response.data };
    } catch (err) {
      if (axios.isAxiosError(err)) {
        const message =
          err.response?.data?.detail ?? err.message ?? 'Upload failed.';
        return { success: false, error: { message } };
      }
      return { success: false, error: { message: 'Unexpected error during upload.' } };
    }
  },

  /**
   * Submit plain text for moderation (manual test input on the Console page).
   *
   * Backend endpoint: POST /sessions/{sessionId}/analyze-text
   * Body: { text: string }
   *
   * NOTE: This endpoint is planned for Issue #4 completion.  If the backend
   * returns 404 the error is surfaced gracefully in the UI.
   */
  async analyzeText(
    sessionId: string,
    text: string,
  ): Promise<ApiResponse<AudioUploadResult>> {
    return request<AudioUploadResult>(`/sessions/${sessionId}/analyze-text`, {
      method: 'POST',
      body: JSON.stringify({ text }),
    });
  },
};

