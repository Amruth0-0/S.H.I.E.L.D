import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';

/** Minimal WebSocket stand-in: records every instance, lets tests fire events. */
class FakeSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  static instances: FakeSocket[] = [];
  readyState = FakeSocket.CONNECTING;
  binaryType = '';
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: unknown }) => void) | null = null;
  onclose: ((e: { code: number; reason: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  closed = false;
  url: string;
  constructor(url: string) {
    this.url = url;
    FakeSocket.instances.push(this);
  }
  close() {
    this.closed = true;
  }
  send() {}
  open() {
    this.readyState = FakeSocket.OPEN;
    this.onopen?.();
  }
  drop(code = 1006, reason = '') {
    this.readyState = FakeSocket.CLOSED;
    this.onclose?.({ code, reason });
  }
  message(obj: unknown) {
    this.onmessage?.({ data: JSON.stringify(obj) });
  }
}

let wsService: typeof import('../websocket.service').wsService;

beforeEach(async () => {
  vi.useFakeTimers();
  vi.spyOn(console, 'info').mockImplementation(() => undefined);
  vi.spyOn(console, 'warn').mockImplementation(() => undefined);
  FakeSocket.instances = [];
  vi.stubGlobal('WebSocket', FakeSocket);
  vi.resetModules();
  ({ wsService } = await import('../websocket.service'));
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const last = () => FakeSocket.instances[FakeSocket.instances.length - 1];

describe('WebSocketService reconnect', () => {
  it('rebuilds the URL (fresh token) before every retry', async () => {
    let n = 0;
    const refreshUrl = vi.fn(async () => `ws://x/ws/audio/s1?token=t${++n}`);
    wsService.reconnect('ws://x/ws/audio/s1?token=t0', refreshUrl);
    last().drop();

    await vi.advanceTimersByTimeAsync(1000);
    expect(refreshUrl).toHaveBeenCalledTimes(1);
    expect(last().url).toBe('ws://x/ws/audio/s1?token=t1');
  });

  it('caps the backoff at 10 s and gives up after the retries run out', async () => {
    wsService.connect({ url: 'ws://x/ws', maxRetries: 6 });
    const delays: number[] = [];
    for (let i = 0; i < 6; i++) {
      const before = FakeSocket.instances.length;
      last().drop();
      let waited = 0;
      while (FakeSocket.instances.length === before) {
        await vi.advanceTimersByTimeAsync(500);
        waited += 500;
      }
      delays.push(waited);
    }
    expect(delays).toEqual([1000, 2000, 4000, 8000, 10000, 10000]);

    last().drop();
    expect(wsService.gaveUp).toBe(true);
    expect(wsService.status).toBe('error');
  });

  it('retryNow starts over after giving up', async () => {
    wsService.connect({ url: 'ws://x/ws', maxRetries: 0 });
    last().drop();
    expect(wsService.gaveUp).toBe(true);

    wsService.retryNow();
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeSocket.instances).toHaveLength(2);
    expect(wsService.gaveUp).toBe(false);
  });

  it('does not retry a policy close, and keeps the reason', async () => {
    wsService.connect({ url: 'ws://x/ws' });
    last().open();
    last().drop(1008, 'Session already active');
    await vi.advanceTimersByTimeAsync(30_000);

    expect(FakeSocket.instances).toHaveLength(1);
    expect(wsService.gaveUp).toBe(true);
    expect(wsService.serverError?.message).toBe('Session already active');
  });

  it('keeps the backend error message and clears it on the next hello', () => {
    wsService.connect({ url: 'ws://x/ws' });
    last().open();
    last().message({ type: 'error', payload: { code: 'models_unavailable', message: 'Moderation models unavailable: ser' } });
    expect(wsService.serverError?.code).toBe('models_unavailable');

    last().message({ type: 'connection_established' });
    expect(wsService.serverError).toBeNull();
  });

  it('closes the old socket when switching endpoint, and a stale retry cannot reopen after disconnect', async () => {
    let release: (v: string) => void = () => undefined;
    const slowRefresh = () => new Promise<string>((r) => (release = r));
    wsService.reconnect('ws://x/ws/audio/s1?token=a', slowRefresh);
    const first = last();
    first.drop();
    await vi.advanceTimersByTimeAsync(1000); // retry waiting on the token refresh

    wsService.disconnect();
    release('ws://x/ws/audio/s1?token=b');
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeSocket.instances).toHaveLength(1);

    wsService.connect({ url: 'ws://x/ws' });
    const control = last();
    wsService.connect({ url: 'ws://x/ws/audio/s2' });
    expect(control.closed).toBe(true);
  });
});
