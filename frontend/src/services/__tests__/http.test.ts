import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';

let http: typeof import('../http');
let fetchMock: ReturnType<typeof vi.fn>;

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

/** A JWT-shaped token whose payload carries `exp` (seconds). */
const token = (expInSeconds: number) =>
  `h.${btoa(JSON.stringify({ exp: Math.floor(Date.now() / 1000) + expInSeconds }))}.s`;

beforeEach(async () => {
  vi.resetModules();
  sessionStorage.clear();
  localStorage.clear();
  fetchMock = vi.fn();
  vi.stubGlobal('fetch', fetchMock);
  http = await import('../http');
});

afterEach(() => vi.unstubAllGlobals());

describe('apiFetch', () => {
  it('refreshes once on a 401 and retries with the new token', async () => {
    sessionStorage.setItem('shield_rt', 'refresh-1');
    http.setAccessToken('old');
    fetchMock
      .mockResolvedValueOnce(json(401, { detail: 'expired' }))
      .mockResolvedValueOnce(json(200, { access_token: 'new' }))
      .mockResolvedValueOnce(json(200, { ok: true }));

    const res = await http.apiJson<{ ok: boolean }>('/history/sessions');
    expect(res.ok).toBe(true);
    const retry = fetchMock.mock.calls[2][1] as RequestInit;
    expect((retry.headers as Record<string, string>).Authorization).toBe('Bearer new');
  });

  it('reports the session as expired when the refresh fails', async () => {
    sessionStorage.setItem('shield_rt', 'refresh-1');
    const expired = vi.fn();
    http.setSessionExpiredHandler(expired);
    fetchMock.mockResolvedValueOnce(json(401, {})).mockResolvedValueOnce(json(401, {}));

    await expect(http.apiFetch('/sessions')).rejects.toMatchObject({ status: 401 });
    expect(expired).toHaveBeenCalledOnce();
    expect(sessionStorage.getItem('shield_rt')).toBeNull();
  });

  it('turns a network failure into the "backend unreachable" message', async () => {
    fetchMock.mockRejectedValueOnce(new TypeError('Failed to fetch'));
    await expect(http.apiFetch('/health')).rejects.toMatchObject({ status: 0, message: http.UNREACHABLE_MESSAGE });
  });

  it('shares one refresh between concurrent callers', async () => {
    sessionStorage.setItem('shield_rt', 'refresh-1');
    fetchMock.mockResolvedValue(json(200, { access_token: 'shared' }));
    const [a, b] = await Promise.all([http.refreshAccessToken(), http.refreshAccessToken()]);
    expect(a).toBe('shared');
    expect(b).toBe('shared');
    expect(fetchMock).toHaveBeenCalledOnce();
  });
});

describe('getFreshAccessToken (WebSocket URLs)', () => {
  it('reuses a token with more than 30 s left', async () => {
    const t = token(600);
    http.setAccessToken(t);
    expect(await http.getFreshAccessToken()).toBe(t);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('refreshes a token about to expire', async () => {
    sessionStorage.setItem('shield_rt', 'refresh-1');
    http.setAccessToken(token(10));
    fetchMock.mockResolvedValueOnce(json(200, { access_token: 'fresh' }));
    expect(await http.getFreshAccessToken()).toBe('fresh');
  });
});
