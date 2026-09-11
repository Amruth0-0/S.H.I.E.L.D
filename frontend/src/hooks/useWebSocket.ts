import { useEffect, useRef, useState, useCallback } from 'react';
import { wsService } from '../services/websocket.service';
import type { ConnectionStatus, WsMessageType } from '../types';

const WS_BASE_URL = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000/ws';
const WS_TOKEN    = import.meta.env.VITE_WS_TOKEN ?? 'shield_secret';

/**
 * useWebSocket
 *
 * Connects to the backend WebSocket and exposes connection status.
 * Manages the lifecycle: connect on mount, disconnect on unmount.
 *
 * - On mount it opens the generic base URL (`/ws`) which is sufficient for
 *   non-audio control messages.
 * - Call `reconnectToSession(sessionId)` after creating a REST session to
 *   upgrade the connection to the session-scoped audio endpoint:
 *   `ws://host/ws/audio/{sessionId}?token=...`
 *   (SessionContext does this automatically when `activeSession` changes.)
 *
 * All components should use this hook instead of interacting with
 * wsService directly.
 */
export function useWebSocket() {
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>(
    wsService.status as ConnectionStatus,
  );
  const connectedRef = useRef(false);

  useEffect(() => {
    if (!connectedRef.current) {
      connectedRef.current = true;
      wsService.connect({ url: WS_BASE_URL });
    }

    const cleanup = wsService.onStatusChange((status) => {
      setConnectionStatus(status as ConnectionStatus);
    });

    return cleanup;
  }, []);

  /** Subscribe to typed WS message events. Returns an unsubscribe function. */
  const subscribe = useCallback(
    <T>(event: WsMessageType | '*', handler: (payload: T) => void) => {
      return wsService.on<T>(event, handler);
    },
    [],
  );

  /** Send a typed JSON message over the open WebSocket. */
  const send = useCallback(<T>(type: WsMessageType, payload: T) => {
    wsService.send(type, payload);
  }, []);

  /** Send raw binary audio data (ArrayBuffer or Blob). */
  const sendBinary = useCallback((data: ArrayBuffer | Blob) => {
    wsService.sendBinary(data);
  }, []);

  /**
   * Reconnect to a session-scoped audio endpoint.
   *
   * Builds the URL: `{WS_BASE_URL_ROOT}/ws/audio/{sessionId}?token={WS_TOKEN}`
   * All existing listeners are preserved across the reconnect.
   */
  const reconnectToSession = useCallback((sessionId: string) => {
    // Strip any trailing path from the base URL to get the root
    const wsRoot = WS_BASE_URL.replace(/\/ws\/?.*$/, '');
    const sessionUrl = `${wsRoot}/ws/audio/${sessionId}?token=${WS_TOKEN}`;
    wsService.reconnect(sessionUrl);
  }, []);

  return { connectionStatus, subscribe, send, sendBinary, reconnectToSession };
}
