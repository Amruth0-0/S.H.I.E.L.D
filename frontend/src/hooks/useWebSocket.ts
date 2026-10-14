import { useEffect, useState, useCallback } from 'react';
import { wsService, type WsServerError } from '../services/websocket.service';
import { authenticatedWsUrl } from '../services/wsAuth';
import type { ConnectionStatus, WsMessageType } from '../types';

/**
 * useWebSocket
 *
 * Exposes the shared WebSocket's status and send/subscribe helpers.
 *
 * It does not open a connection: SessionContext owns that (the generic
 * `/ws?token=<JWT>` control channel when signed in, the session-scoped
 * `/ws/audio/{sessionId}` endpoint while a session is active). A hook that
 * connected on mount replaced the session socket whenever a component using
 * it mounted mid-session.
 *
 * All components should use this hook instead of interacting with
 * wsService directly.
 */
export function useWebSocket() {
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>(
    wsService.status as ConnectionStatus,
  );
  const [gaveUp, setGaveUp] = useState(wsService.gaveUp);
  const [serverError, setServerError] = useState<WsServerError | null>(wsService.serverError);

  useEffect(() => {
    const sync = (status: string) => {
      setConnectionStatus(status as ConnectionStatus);
      setGaveUp(wsService.gaveUp);
      setServerError(wsService.serverError);
    };
    sync(wsService.status);
    const offStatus = wsService.onStatusChange(sync);
    // The backend's `error` message (e.g. models_unavailable) arrives before its close.
    const offError = wsService.on('error', () => setServerError(wsService.serverError));
    const offHello = wsService.on('connection_established', () => setServerError(null));
    return () => {
      offStatus();
      offError();
      offHello();
    };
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

  /** Try again now after the service gave up (a "Retry" button). */
  const retry = useCallback(() => wsService.retryNow(), []);

  /**
   * Reconnect to a session-scoped audio endpoint.
   *
   * Builds the URL: `{WS_ROOT}/ws/audio/{sessionId}?token=<JWT access token>`
   * All existing listeners are preserved across the reconnect.
   */
  const reconnectToSession = useCallback((sessionId: string) => {
    const refreshUrl = () => authenticatedWsUrl(`/ws/audio/${sessionId}`);
    void refreshUrl().then((url) => {
      if (url) wsService.reconnect(url, refreshUrl);
    });
  }, []);

  return { connectionStatus, gaveUp, serverError, subscribe, send, sendBinary, retry, reconnectToSession };
}
