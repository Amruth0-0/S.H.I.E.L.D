/**
 * Response-shape adapters for the real FastAPI backend. Fixtures are copied
 * from responses of a local backend (PIPELINE_MODE=mock).
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import axios, { AxiosError, AxiosHeaders } from 'axios';

vi.mock('../http', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../http')>();
  return { ...actual, refreshAccessToken: vi.fn() };
});

import { errorMessageFor, refreshAccessToken } from '../http';
import {
  moderationApi,
  normaliseSession,
  normaliseUploadResult,
  uploadContentType,
  uploadErrorMessage,
} from '../api.service';
import { normaliseSummaryRow } from '../analytics.service';
import type { AudioUploadResult } from '../../types';

function axiosError(status: number | undefined, data?: unknown): AxiosError {
  const config = { headers: new AxiosHeaders() };
  return new AxiosError(
    'Request failed',
    status === undefined ? 'ERR_NETWORK' : 'ERR_BAD_REQUEST',
    config,
    undefined,
    status === undefined ? undefined : { status, statusText: '', data, headers: {}, config },
  );
}

const NO_DECISION_RESULT: AudioUploadResult = {
  sessionId: 'up-2',
  eventId: '',
  transcript: '',
  emotion: { emotion: 'neutral', confidence: 0.3, timestamp: '2026-10-10T12:07:15Z' },
  toxicity: { label: 'unknown', confidence: 0, timestamp: '2026-10-10T12:07:15Z', isToxic: false },
  severity: 'safe',
  action: 'allow',
  reason: "SER never triggered (peak emotion='neutral', confidence=0.30). No moderation needed.",
  events: [],
  chunksAnalyzed: 11,
  speechChunks: 11,
  durationSec: 3,
};

describe('normaliseSession', () => {
  const now = new Date('2026-10-10T12:00:00Z');

  it('maps POST /sessions (snake_case, no counts) to Session', () => {
    const s = normaliseSession(
      {
        id: 'session_abc',
        session_id: 'session_abc',
        status: 'active',
        created_at: '2026-10-10T12:07:15Z',
        bytes_received: 0,
        chunks_produced: 0,
      },
      now,
    );
    expect(s).toEqual({
      id: 'session_abc',
      status: 'active',
      startedAt: '2026-10-10T12:07:15Z',
      endedAt: undefined,
      eventCount: 0,
      flaggedCount: 0,
    });
  });

  it('maps a GET /sessions live row (session_id + duration_seconds)', () => {
    const s = normaliseSession(
      { session_id: 'live-1', is_active: true, duration_seconds: 90, bytes_received: 8000 },
      now,
    );
    expect(s.id).toBe('live-1');
    expect(s.status).toBe('active');
    expect(s.startedAt).toBe('2026-10-10T11:58:30.000Z');
  });

  it('keeps an inactive status from GET /sessions/{id}', () => {
    expect(normaliseSession({ id: 'x', session_id: 'x', status: 'inactive' }, now).status).toBe(
      'inactive',
    );
  });
});

describe('normaliseSummaryRow', () => {
  it('coerces pandas output for a session without decisions', () => {
    const row = normaliseSummaryRow({
      session_id: 'session_dedd',
      user_id: 1,
      created_at: '2026-10-10T12:07:15.158118+00:00',
      ended_at: 'NaT',
      is_active: 1,
      total_decisions: null,
      avg_emotion_conf: null,
      avg_toxicity_conf: null,
      avg_fusion_score: null,
      dominant_action: null,
    });
    expect(row).toMatchObject({
      ended_at: null,
      is_active: true,
      total_decisions: 0,
      avg_toxicity_conf: null,
      dominant_action: null,
    });
  });

  it('keeps numbers for a session with decisions', () => {
    const row = normaliseSummaryRow({
      session_id: 'up-1',
      is_active: 0,
      total_decisions: 1.0,
      avg_toxicity_conf: 0.95,
      avg_fusion_score: 0.05,
      dominant_action: 'allow',
    });
    expect(row.is_active).toBe(false);
    expect(row.total_decisions).toBe(1);
    expect(row.avg_toxicity_conf).toBe(0.95);
  });
});

describe('errorMessageFor', () => {
  it('joins FastAPI 422 validation errors', () => {
    const body = {
      detail: [
        {
          type: 'string_too_short',
          loc: ['body', 'text'],
          msg: 'String should have at least 1 character',
        },
      ],
    };
    expect(errorMessageFor(422, body)).toBe('String should have at least 1 character');
  });

  it('explains a bare (non-JSON) 500', () => {
    expect(errorMessageFor(500, undefined)).toMatch(/Server error \(HTTP 500\)/);
  });

  it('prefers a string detail', () => {
    expect(errorMessageFor(404, { detail: "Session 'x' not found." })).toBe(
      "Session 'x' not found.",
    );
  });
});

describe('upload helpers', () => {
  it('derives a content type from the extension when the browser reports none', () => {
    expect(uploadContentType({ name: 'clip.FLAC', type: '' })).toBe('audio/flac');
    expect(uploadContentType({ name: 'clip.wav', type: 'audio/x-wav' })).toBe('audio/x-wav');
    expect(uploadContentType({ name: 'clip.bin', type: '' })).toBe('application/octet-stream');
  });

  it('turns backend failures into actionable messages', () => {
    expect(
      uploadErrorMessage(axiosError(415, { detail: 'Unsupported or corrupt audio file.' })),
    ).toBe('Unsupported or corrupt audio file.');
    expect(
      uploadErrorMessage(
        axiosError(503, { detail: 'Moderation models unavailable: ser: missing' }),
      ),
    ).toMatch(/fetch_models\.sh/);
    expect(uploadErrorMessage(axiosError(413, { detail: 'Upload too large.' }))).toMatch(
      /2 minutes/,
    );
    expect(uploadErrorMessage(axiosError(undefined))).toMatch(/Backend unreachable/);
  });

  it('fills optional result fields', () => {
    const { events, chunksAnalyzed, reason, ...rest } = NO_DECISION_RESULT;
    void events;
    void chunksAnalyzed;
    void reason;
    const r = normaliseUploadResult(rest as AudioUploadResult);
    expect(r.events).toEqual([]);
    expect(r.chunksAnalyzed).toBe(0);
    expect(r.reason).toBe('');
  });
});

describe('moderationApi.uploadFile', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.mocked(refreshAccessToken).mockReset();
  });

  it('refreshes an expired token once and retries the upload', async () => {
    const post = vi
      .spyOn(axios, 'post')
      .mockRejectedValueOnce(axiosError(401, { detail: 'Could not validate credentials.' }))
      .mockResolvedValueOnce({ data: NO_DECISION_RESULT });
    vi.mocked(refreshAccessToken).mockResolvedValue('fresh-token');

    const file = new File([new Uint8Array(4)], 'clip.wav', { type: 'audio/wav' });
    const res = await moderationApi.uploadFile('up-2', file);

    expect(post).toHaveBeenCalledTimes(2);
    expect(res).toEqual({ success: true, data: NO_DECISION_RESULT });
  });

  it('reports an expired session when the refresh fails', async () => {
    vi.spyOn(axios, 'post').mockRejectedValue(
      axiosError(401, { detail: 'Could not validate credentials.' }),
    );
    vi.mocked(refreshAccessToken).mockResolvedValue(null);

    const file = new File([new Uint8Array(4)], 'clip.wav', { type: 'audio/wav' });
    const res = await moderationApi.uploadFile('up-2', file);

    expect(res.success).toBe(false);
    if (!res.success) expect(res.error.message).toMatch(/Sign in again/);
  });
});
