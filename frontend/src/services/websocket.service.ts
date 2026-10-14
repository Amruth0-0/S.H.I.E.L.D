import type { WsMessage, WsMessageType } from '../types';

type EventHandler<T = unknown> = (payload: T) => void;

/** Returns a fresh URL (new access token) for a reconnect, or null when signed out. */
export type WsUrlRefresher = () => Promise<string | null>;

interface WebSocketServiceOptions {
  url: string;
  maxRetries?: number;
  retryDelayMs?: number;
  /** Called before every automatic retry; the URL carries a JWT that expires. */
  refreshUrl?: WsUrlRefresher;
}

const DEFAULT_OPTIONS = {
  maxRetries: 10,
  retryDelayMs: 1000,
  /** Backoff cap: 1, 2, 4, 8, 10, 10 … s (about 1.5 min over 10 tries). */
  maxRetryDelayMs: 10_000,
};

/**
 * Close codes the server sends on purpose; retrying the same request cannot
 * succeed (policy violation, unsupported data, frame too big).
 */
const FATAL_CLOSE_CODES = new Set([1003, 1008, 1009]);

/** Backend `{type: "error", payload: {code, message}}` message. */
export interface WsServerError {
  code?: string;
  message: string;
}

/**
 * Singleton WebSocket service.
 *
 * All components should consume this via the `useWebSocket` hook.
 * Do NOT open raw WebSocket connections in components.
 */
class WebSocketService {
  private socket: WebSocket | null = null;
  private url: string = '';
  private retries: number = 0;
  private maxRetries: number = DEFAULT_OPTIONS.maxRetries;
  private retryDelayMs: number = DEFAULT_OPTIONS.retryDelayMs;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private listeners: Map<WsMessageType | '*', Set<EventHandler>> = new Map();
  private statusListeners: Set<(status: string) => void> = new Set();
  private _status: string = 'disconnected';
  private refreshUrl: WsUrlRefresher | null = null;
  private _gaveUp = false;
  private _serverError: WsServerError | null = null;
  /** Bumped by every explicit connect/reconnect/disconnect; stale async reopens bail out. */
  private generation = 0;

  // ─── Connection ──────────────────────────────────────────────────────────

  connect(options: WebSocketServiceOptions): void {
    // Already connected / connecting to the same URL — no-op
    if (
      this.socket &&
      this.url === options.url &&
      (this.socket.readyState === WebSocket.CONNECTING || this.socket.readyState === WebSocket.OPEN)
    ) {
      return;
    }
    // A retry backoff is in-flight for the same URL — do not interrupt it or reset retries
    if (this.retryTimer !== null && this.url === options.url) {
      return;
    }
    this._clearRetryTimer();
    this._dropSocket('Switching endpoint');
    this.url = options.url;
    this.maxRetries = options.maxRetries ?? DEFAULT_OPTIONS.maxRetries;
    this.retryDelayMs = options.retryDelayMs ?? DEFAULT_OPTIONS.retryDelayMs;
    this.refreshUrl = options.refreshUrl ?? null;
    this.retries = 0;
    this.generation++;
    this._openSocket();
  }

  disconnect(): void {
    this._clearRetryTimer();
    this.generation++;
    this.retries = this.maxRetries; // prevent auto-reconnect
    this.refreshUrl = null;
    this._gaveUp = false;
    this._serverError = null;
    this._dropSocket('Client disconnected');
    this._setStatus('disconnected');
  }

  /**
   * Reconnect to a new URL, preserving all event listeners.
   *
   * Used to switch to a session-scoped WebSocket endpoint after the REST API
   * creates a session, e.g. `ws://localhost:8000/ws/audio/{sessionId}?token=...`
   */
  reconnect(url: string, refreshUrl?: WsUrlRefresher): void {
    if (
      this.url === url &&
      this.socket &&
      (this.socket.readyState === WebSocket.CONNECTING || this.socket.readyState === WebSocket.OPEN)
    ) {
      return;
    }
    this._clearRetryTimer();
    this._dropSocket('Reconnecting to new endpoint');
    this.url = url;
    this.refreshUrl = refreshUrl ?? null;
    this.retries = 0;
    this.generation++;
    this._serverError = null;
    this._openSocket();
  }

  /** Manual retry after the service gave up (the UI's "Retry" button). */
  retryNow(): void {
    if (this.socket || !this.url) return;
    this._clearRetryTimer();
    this.retries = 0;
    void this._reopen();
  }

  // ─── Send ─────────────────────────────────────────────────────────────────

  send<T>(type: WsMessageType, payload: T): void {
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ type, payload }));
    }
  }

  sendBinary(data: ArrayBuffer | Blob): void {
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(data);
    }
  }

  // ─── Event Listeners ─────────────────────────────────────────────────────

  on<T>(event: WsMessageType | '*', handler: EventHandler<T>): () => void {
    if (!this.listeners.has(event)) {
      this.listeners.set(event, new Set());
    }
    this.listeners.get(event)!.add(handler as EventHandler);

    // Return cleanup function
    return () => this.off(event, handler as EventHandler);
  }

  off(event: WsMessageType | '*', handler: EventHandler): void {
    this.listeners.get(event)?.delete(handler);
  }

  onStatusChange(handler: (status: string) => void): () => void {
    this.statusListeners.add(handler);
    return () => this.statusListeners.delete(handler);
  }

  get status(): string {
    return this._status;
  }

  /** True after the retries ran out or the server refused the connection for good. */
  get gaveUp(): boolean {
    return this._gaveUp;
  }

  /** Last `error` message the backend sent (e.g. models_unavailable); null once connected again. */
  get serverError(): WsServerError | null {
    return this._serverError;
  }

  // ─── Private ─────────────────────────────────────────────────────────────

  private _openSocket(): void {
    this._gaveUp = false;
    this._setStatus('connecting');
    const socket = new WebSocket(this.url);
    socket.binaryType = 'arraybuffer';
    this.socket = socket;

    socket.onopen = () => {
      if (this.socket !== socket) return;
      this.retries = 0;
      this._setStatus('connected');
    };

    socket.onmessage = (event: MessageEvent) => {
      if (this.socket !== socket) return;
      if (typeof event.data === 'string') {
        try {
          const message = JSON.parse(event.data) as WsMessage;
          // Backend emits flat payloads ({type, ...fields}); fall back to the
          // whole message when there is no nested `payload` member.
          const payload = (message as { payload?: unknown }).payload ?? message;
          if (message.type === 'error') {
            const p = payload as Partial<WsServerError>;
            this._serverError = { code: p.code, message: p.message ?? 'Backend reported an error.' };
          } else if (message.type === 'connection_established') {
            this._serverError = null;
          }
          this._dispatch(message.type, payload);
          this._dispatch('*', message);
        } catch {
          // Length only: a message can carry a transcript.
          console.error(`[WebSocketService] Failed to parse a ${event.data.length}-char message.`);
        }
      }
    };

    socket.onclose = (event: CloseEvent) => {
      if (this.socket !== socket) return;
      this.socket = null;
      if (event.code === 1000) {
        // Clean close — do not reconnect
        this._setStatus('disconnected');
        return;
      }
      if (FATAL_CLOSE_CODES.has(event.code)) {
        this._serverError ??= { code: String(event.code), message: event.reason || 'The backend closed the connection.' };
        this._giveUp();
        return;
      }
      this._setStatus('disconnected');
      this._scheduleReconnect();
    };

    socket.onerror = () => {
      if (this.socket !== socket) return;
      this._setStatus('error');
    };
  }

  private _scheduleReconnect(): void {
    if (this.retries >= this.maxRetries) {
      console.warn('[WebSocketService] Max retries reached. Giving up.');
      this._giveUp();
      return;
    }
    const delay = Math.min(this.retryDelayMs * Math.pow(2, this.retries), DEFAULT_OPTIONS.maxRetryDelayMs);
    this.retries++;
    console.info(`[WebSocketService] Reconnecting in ${delay}ms (attempt ${this.retries})`);
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null; // clear before opening so connect() guard doesn't block after this fires
      void this._reopen();
    }, delay);
  }

  /** Open again, first fetching a URL with a fresh token when a refresher is set. */
  private async _reopen(): Promise<void> {
    if (this.refreshUrl) {
      const gen = this.generation;
      const fresh = await this.refreshUrl().catch(() => null);
      if (gen !== this.generation || this.socket) return; // superseded meanwhile
      if (!fresh) {
        this._giveUp(); // signed out
        return;
      }
      this.url = fresh;
    }
    this._openSocket();
  }

  /** Close the current socket without triggering its handlers (no reconnect). */
  private _dropSocket(reason: string): void {
    if (!this.socket) return;
    const prevSocket = this.socket;
    this.socket = null;
    prevSocket.onopen = null;
    prevSocket.onmessage = null;
    prevSocket.onclose = null;
    prevSocket.onerror = null;
    prevSocket.close(1000, reason);
  }

  private _giveUp(): void {
    this._gaveUp = true;
    this._setStatus('error');
  }

  private _clearRetryTimer(): void {
    if (this.retryTimer !== null) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
  }

  /** @internal — exposed for mock injection in development only */
  _dispatch(type: string, payload: unknown): void {
    this.listeners.get(type as WsMessageType)?.forEach((handler) => handler(payload));
  }

  private _setStatus(status: string): void {
    this._status = status;
    this.statusListeners.forEach((handler) => handler(status));
  }
}

// Export as a singleton
export const wsService = new WebSocketService();
