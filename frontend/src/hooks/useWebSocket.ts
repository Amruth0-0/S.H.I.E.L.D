import { useEffect, useRef, useState, useCallback } from 'react';
import { wsService } from '../services/websocket.service';
import type { ConnectionStatus, WsMessageType } from '../types';

const WS_URL = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000/ws';

/**
 * useWebSocket
 *
 * Connects to the backend WebSocket and exposes connection status.
 * Manages the lifecycle: connect on mount, disconnect on unmount.
 * All components should use this hook instead of interacting with wsService directly.
 */
export function useWebSocket() {
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>(
    wsService.status as ConnectionStatus,
  );
  const connectedRef = useRef(false);

  useEffect(() => {
    if (!connectedRef.current) {
      connectedRef.current = true;
      wsService.connect({ url: WS_URL });
    }

    const cleanup = wsService.onStatusChange((status) => {
      setConnectionStatus(status as ConnectionStatus);
    });

    return cleanup;
  }, []);

  const subscribe = useCallback(
    <T>(event: WsMessageType | '*', handler: (payload: T) => void) => {
      return wsService.on<T>(event, handler);
    },
    [],
  );

  const send = useCallback(<T>(type: WsMessageType, payload: T) => {
    wsService.send(type, payload);
  }, []);

  const sendBinary = useCallback((data: ArrayBuffer | Blob) => {
    wsService.sendBinary(data);
  }, []);

  return { connectionStatus, subscribe, send, sendBinary };
}
