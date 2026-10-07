import type { WsMessage, WsMessageType } from '../types';

type EventHandler<T = unknown> = (payload: T) => void;

interface WebSocketServiceOptions {
  url: string;
  maxRetries?: number;
  retryDelayMs?: number;
}

const DEFAULT_OPTIONS: Required<Omit<WebSocketServiceOptions, 'url'>> = {
  maxRetries: 10,
  retryDelayMs: 1000,
};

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
    const isNewUrl = this.url !== options.url;
    this.url = options.url;
    this.maxRetries = options.maxRetries ?? DEFAULT_OPTIONS.maxRetries;
    this.retryDelayMs = options.retryDelayMs ?? DEFAULT_OPTIONS.retryDelayMs;
    // Only reset the retry counter when switching to a different URL
    if (isNewUrl) {
      this.retries = 0;
    }
    this._openSocket();
  }

  disconnect(): void {
    this._clearRetryTimer();
    this.retries = this.maxRetries; // prevent auto-reconnect
    if (this.socket) {
      const prevSocket = this.socket;
      this.socket = null;
      prevSocket.onopen = null;
      prevSocket.onmessage = null;
      prevSocket.onclose = null;
      prevSocket.onerror = null;
      prevSocket.close(1000, 'Client disconnected');
    }
    this._setStatus('disconnected');
  }

  /**
   * Reconnect to a new URL, preserving all event listeners.
   *
   * Used to switch to a session-scoped WebSocket endpoint after the REST API
   * creates a session, e.g. `ws://localhost:8000/ws/audio/{sessionId}?token=...`
   */
  reconnect(url: string): void {
    if (
      this.url === url &&
      this.socket &&
      (this.socket.readyState === WebSocket.CONNECTING || this.socket.readyState === WebSocket.OPEN)
    ) {
      return;
    }
    this._clearRetryTimer();
    if (this.socket) {
      const prevSocket = this.socket;
      this.socket = null;
      prevSocket.onopen = null;
      prevSocket.onmessage = null;
      prevSocket.onclose = null;
      prevSocket.onerror = null;
      prevSocket.close(1000, 'Reconnecting to new endpoint');
    }
    this.url = url;
    this.retries = 0;
    this._openSocket();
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

  // ─── Private ─────────────────────────────────────────────────────────────

  private _openSocket(): void {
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
          this._dispatch(message.type, payload);
          this._dispatch('*', message);
        } catch {
          console.error('[WebSocketService] Failed to parse message:', event.data);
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
      return;
    }
    const delay = this.retryDelayMs * Math.pow(2, this.retries);
    this.retries++;
    console.info(`[WebSocketService] Reconnecting in ${delay}ms (attempt ${this.retries})`);
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null; // clear before opening so connect() guard doesn't block after this fires
      this._openSocket();
    }, delay);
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
