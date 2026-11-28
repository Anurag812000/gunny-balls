/**
 * Custom React Hook: useTelemetry
 * Manages WebSocket connection to FastAPI backend (/ws/telemetry) with staleness detection,
 * automatic reconnect, clean unmount teardown, and periodic REST settings refresh
 * (settings always reflect what the running pipeline reports).
 */

import { useState, useEffect, useRef, useCallback } from 'react';
import {
  BACKEND_WS_URL,
  STALE_TIMEOUT_MS,
  RECONNECT_DELAY_MS,
  SETTINGS_REFRESH_MS,
} from '../config';
import {
  fetchSettings,
  mapBackendSettings,
  mapBackendSettingsInfo,
  mapTelemetryPayload,
} from '../services/api';
import type {
  ConnectionStatus,
  TelemetryStreamState,
  LiveTelemetryData,
  InspectionSettings,
  SettingsInfo,
  BackendTelemetryResponse,
} from '../types';

export interface UseTelemetryReturn {
  telemetry: LiveTelemetryData | null;
  backendSettings: InspectionSettings | null;
  settingsInfo: SettingsInfo | null;
  refreshSettings: () => void;
  connectionStatus: ConnectionStatus;
  streamState: TelemetryStreamState;
  hasReceivedTelemetry: boolean;
  error: string | null;
  lastMessageTime: Date | null;
  sequenceId: number | null;
  isLive: boolean;
  reconnect: () => void;
}

export function useTelemetry(): UseTelemetryReturn {
  const [telemetry, setTelemetry] = useState<LiveTelemetryData | null>(null);
  const [hasReceivedTelemetry, setHasReceivedTelemetry] = useState<boolean>(false);
  const [backendSettings, setBackendSettings] = useState<InspectionSettings | null>(null);
  const [settingsInfo, setSettingsInfo] = useState<SettingsInfo | null>(null);
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('connecting');
  const [error, setError] = useState<string | null>(null);
  const [lastMessageTime, setLastMessageTime] = useState<Date | null>(null);
  const [sequenceId, setSequenceId] = useState<number | null>(null);

  // References to track active sockets and timers across renders
  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const staleTimerRef = useRef<number | null>(null);
  const isMountedRef = useRef<boolean>(true);
  const connectWebSocketRef = useRef<() => void>(() => {});

  // Helper to clear staleness watchdog timer
  const clearStaleTimer = useCallback(() => {
    if (staleTimerRef.current !== null) {
      window.clearTimeout(staleTimerRef.current);
      staleTimerRef.current = null;
    }
  }, []);

  // Helper to reset staleness watchdog
  const resetStaleTimer = useCallback(() => {
    clearStaleTimer();
    staleTimerRef.current = window.setTimeout(() => {
      if (!isMountedRef.current) return;
      setConnectionStatus((curr) => (curr === 'connected' ? 'stale' : curr));
    }, STALE_TIMEOUT_MS);
  }, [clearStaleTimer]);

  // Schedule auto-reconnection using ref to avoid circular callback initialization
  const scheduleReconnect = useCallback(() => {
    if (!isMountedRef.current) return;
    if (reconnectTimerRef.current !== null) return;

    reconnectTimerRef.current = window.setTimeout(() => {
      reconnectTimerRef.current = null;
      if (isMountedRef.current) {
        setConnectionStatus('connecting');
        connectWebSocketRef.current();
      }
    }, RECONNECT_DELAY_MS);
  }, []);

  // Connect or reconnect WebSocket
  const connectWebSocket = useCallback(() => {
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }

    if (socketRef.current) {
      try {
        socketRef.current.onopen = null;
        socketRef.current.onmessage = null;
        socketRef.current.onerror = null;
        socketRef.current.onclose = null;
        socketRef.current.close();
      } catch {
        // Ignore close errors
      }
      socketRef.current = null;
    }

    if (!isMountedRef.current) return;

    let ws: WebSocket;
    try {
      ws = new WebSocket(BACKEND_WS_URL);
      socketRef.current = ws;
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'WebSocket initialization failed';
      setError(msg);
      setConnectionStatus('disconnected');
      scheduleReconnect();
      return;
    }

    ws.onopen = () => {
      if (!isMountedRef.current) {
        ws.close();
        return;
      }
      setConnectionStatus('connected');
      setError(null);
      resetStaleTimer();
    };

    ws.onmessage = (event: MessageEvent) => {
      if (!isMountedRef.current) return;

      try {
        const rawPayload: BackendTelemetryResponse = JSON.parse(event.data);
        const mapped = mapTelemetryPayload(rawPayload);

        setHasReceivedTelemetry(true);
        setTelemetry(mapped);
        setSequenceId(mapped.sequenceId);
        setLastMessageTime(new Date());

        if (mapped.isStale) {
          setConnectionStatus('stale');
        } else {
          setConnectionStatus('connected');
        }

        resetStaleTimer();
      } catch (parseErr) {
        console.error('[useTelemetry] Failed to parse WebSocket packet:', parseErr);
      }
    };

    ws.onerror = () => {
      if (!isMountedRef.current) return;
      setError('WebSocket connection error');
    };

    ws.onclose = () => {
      if (!isMountedRef.current) return;
      clearStaleTimer();
      setConnectionStatus('disconnected');
      scheduleReconnect();
    };
  }, [clearStaleTimer, resetStaleTimer, scheduleReconnect]);

  useEffect(() => {
    connectWebSocketRef.current = connectWebSocket;
  }, [connectWebSocket]);

  // Manual reconnect trigger
  const handleManualReconnect = useCallback(() => {
    clearStaleTimer();
    setConnectionStatus('connecting');
    connectWebSocket();
  }, [clearStaleTimer, connectWebSocket]);

  // Settings as reported by the backend (live pipeline values, or last known values marked VISION_OFFLINE).
  // State is only replaced when something changed, so an operator's unsaved edits are not disturbed.
  const loadSettings = useCallback((signal?: AbortSignal) => {
    fetchSettings(signal)
      .then((settings) => {
        if (!isMountedRef.current) return;
        const values = mapBackendSettings(settings);
        const info = mapBackendSettingsInfo(settings);
        setBackendSettings((prev) => (JSON.stringify(prev) === JSON.stringify(values) ? prev : values));
        setSettingsInfo((prev) => (JSON.stringify(prev) === JSON.stringify(info) ? prev : info));
      })
      .catch((err) => {
        // Backend not reachable: keep the last values (panels show the backend/stream state)
        console.debug('[useTelemetry] Settings fetch failed:', err?.message);
      });
  }, []);

  const refreshSettings = useCallback(() => loadSettings(), [loadSettings]);

  // Main lifecycle effect
  useEffect(() => {
    isMountedRef.current = true;
    const abortController = new AbortController();

    // 1. Fetch settings via REST now and periodically (the vision process may start after the page)
    loadSettings(abortController.signal);
    const settingsTimer = window.setInterval(() => loadSettings(abortController.signal), SETTINGS_REFRESH_MS);

    // 2. Open WebSocket connection
    // oxlint-disable-next-line react/set-state-in-effect
    connectWebSocket();

    // 3. Strict cleanup on unmount
    return () => {
      isMountedRef.current = false;
      abortController.abort();
      window.clearInterval(settingsTimer);

      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }

      clearStaleTimer();

      if (socketRef.current) {
        try {
          socketRef.current.onopen = null;
          socketRef.current.onmessage = null;
          socketRef.current.onerror = null;
          socketRef.current.onclose = null;
          socketRef.current.close();
        } catch {
          // Ignore close errors
        }
        socketRef.current = null;
      }
    };
  }, [connectWebSocket, clearStaleTimer, loadSettings]);

  // Derive granular telemetry data stream availability state
  let streamState: TelemetryStreamState = 'waiting';
  if (connectionStatus === 'disconnected') {
    streamState = 'disconnected';
  } else if (!hasReceivedTelemetry || telemetry === null) {
    streamState = 'waiting';
  } else if (connectionStatus === 'stale') {
    streamState = 'stale';
  } else if (connectionStatus === 'connected') {
    streamState = 'live';
  } else if (connectionStatus === 'connecting') {
    streamState = hasReceivedTelemetry ? 'disconnected' : 'waiting';
  }

  const isLive = streamState === 'live';

  return {
    telemetry,
    backendSettings,
    settingsInfo,
    refreshSettings,
    connectionStatus,
    streamState,
    hasReceivedTelemetry,
    error,
    lastMessageTime,
    sequenceId,
    isLive,
    reconnect: handleManualReconnect,
  };
}
