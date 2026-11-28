import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { Header } from './components/Header';
import { CameraFeed } from './components/CameraFeed';
import { DetectionSummary } from './components/DetectionSummary';
import { PLCStatusPanel } from './components/PLCStatusPanel';
import { PerformanceMetrics } from './components/PerformanceMetrics';
import { InspectionSettingsPanel } from './components/InspectionSettings';
import { INITIAL_SETTINGS } from './mockData';
import type {
  BallDetection,
  InspectionSettings,
  TelemetryMetrics,
  PLCStatus,
  LiveTelemetryData,
  ConditionState,
  TelemetryStreamState,
} from './types';
import { useTelemetry } from './hooks/useTelemetry';
import { BACKEND_HTTP_URL } from './config';
import { patchSettings, mapFrontendToBackendSettings, mapConfirmedSettings, restartVision } from './services/api';
import type { SettingsUpdateResponse } from './types';

interface AppProps {
  username: string | null;
  onLogout: () => void;
}

export const App: React.FC<AppProps> = ({ username, onLogout }) => {
  // Connect to the FastAPI backend telemetry WebSocket via custom hook
  const {
    telemetry,
    backendSettings,
    settingsInfo,
    refreshSettings,
    connectionStatus,
    streamState,
    sequenceId,
  } = useTelemetry();

  // Local operator inspection settings
  const [settings, setSettings] = useState<InspectionSettings>(INITIAL_SETTINGS);

  // Observable settings confirmation state
  const [applyState, setApplyState] = useState<'idle' | 'pending' | 'success' | 'warning' | 'error'>('idle');
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  // No camera read-back is known until the pipeline confirms one (never pre-filled as verified)
  const [cameraReadbackUs, setCameraReadbackUs] = useState<number | null>(null);
  const [cameraReadbackVerified, setCameraReadbackVerified] = useState<boolean | null>(null);
  const [restartRequired, setRestartRequired] = useState<boolean>(false);

  // Settings shown are the ones the backend reports (refreshed periodically and after each apply);
  // the settings panel keeps an operator's unsaved draft while it is being edited.
  useEffect(() => {
    if (backendSettings) {
      // oxlint-disable-next-line react/set-state-in-effect
      setSettings(backendSettings);
    }
  }, [backendSettings]);

  // Live camera read-back reported by the pipeline (none while the vision process is offline)
  useEffect(() => {
    if (settingsInfo) {
      // oxlint-disable-next-line react/set-state-in-effect
      setCameraReadbackUs(settingsInfo.cameraReadbackUs);
      setCameraReadbackVerified(settingsInfo.cameraReadbackVerified);
    }
  }, [settingsInfo]);

  // Display playback buffer (operator pause freezes the telemetry panels; the video stays live)
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [frozenSnapshot, setFrozenSnapshot] = useState<LiveTelemetryData | null>(null);

  // Toggle play/pause: freeze frame on pause
  const handleTogglePlay = useCallback(() => {
    setIsPlaying((prev) => {
      if (prev && telemetry) {
        setFrozenSnapshot(telemetry);
      }
      return !prev;
    });
  }, [telemetry]);

  // Handle clearing / resetting display buffers
  const handleResetBuffers = useCallback(() => {
    setFrozenSnapshot(null);
  }, []);

  const isWaiting = streamState === 'waiting';
  // A paused (frozen) snapshot is never presented as live: panels get the NOT-LIVE 'stale' state
  const displayStreamState: TelemetryStreamState = !isPlaying && !isWaiting ? 'stale' : streamState;

  // Single source for every panel: the backend telemetry (or the operator's frozen snapshot).
  // Counts, condition and PLC state are used exactly as published by the vision process,
  // the same values that drive the PLC output; nothing is recomputed or substituted here.
  const activeData = useMemo<LiveTelemetryData | null>(() => {
    if (isWaiting) return null;
    if (!isPlaying && frozenSnapshot) return frozenSnapshot;
    return telemetry ?? frozenSnapshot;
  }, [isWaiting, isPlaying, frozenSnapshot, telemetry]);

  const balls = useMemo<BallDetection[]>(() => (activeData ? activeData.balls : []), [activeData]);
  const metrics: TelemetryMetrics | null = activeData ? activeData.metrics : null;
  const qualifyingCount = activeData ? activeData.qualifyingCount : null;
  const totalCount = activeData ? activeData.totalCount : null;
  const conditionState: ConditionState = activeData ? activeData.conditionState : 'UNKNOWN';
  const invalidReason = activeData ? activeData.invalidReason : null;
  const requiredCount = activeData?.requiredCount ?? settings.requiredBalls;
  const minDiameterMm = activeData?.minDiameterMm ?? settings.minDiameterMm;
  const confirmFrames = activeData?.confirmFrames ?? activeData?.plcStatus.consecutiveRequiredFrames ?? 3;

  // PLC status as reported by the PLC writer; only the link flag is cleared when the backend is offline
  const plcStatus = useMemo<PLCStatus | null>(() => {
    if (!activeData) return null;
    const base = { ...activeData.plcStatus };
    if (streamState === 'disconnected') {
      base.connected = false;
    }
    return base;
  }, [activeData, streamState]);

  // Show a PATCH result: only values the pipeline confirmed are displayed as active settings.
  const handleSettingsResponse = useCallback((res: SettingsUpdateResponse) => {
    const confirmed = mapConfirmedSettings(res.confirmed);
    setSettings((prev) => ({ ...prev, ...confirmed }));
    const notApplied = res.status === 'saved_pending' || res.status === 'partial_failure';
    setApplyState(notApplied ? 'warning' : 'success');
    setStatusMessage(res.message || (notApplied ? 'Settings saved but not (fully) applied.' : 'Settings applied to the running vision pipeline.'));
    if (res.readback?.exposure_us !== undefined && res.readback?.exposure_us !== null) {
      setCameraReadbackUs(res.readback.exposure_us);
      setCameraReadbackVerified(Boolean(res.readback.exposure_verified));
    }
    setRestartRequired(Boolean(res.restart_required));
  }, []);

  // Handler: Apply validated settings live to backend and running vision pipeline
  const handleApplySettings = useCallback(async (newSettings: Partial<InspectionSettings>) => {
    setApplyState('pending');
    setStatusMessage(null);
    try {
      const res = await patchSettings(mapFrontendToBackendSettings(newSettings));
      handleSettingsResponse(res);
    } catch (err: any) {
      setApplyState('error');
      setStatusMessage(err.message || 'Failed to apply settings to active pipeline.');
    } finally {
      // Re-read what the pipeline is actually using
      refreshSettings();
    }
  }, [handleSettingsResponse, refreshSettings]);

  // Handler: Reset settings to baseline defaults (same confirmation rules as Apply)
  const handleResetSettings = useCallback(async () => {
    setApplyState('pending');
    setStatusMessage(null);
    try {
      const res = await patchSettings(mapFrontendToBackendSettings(INITIAL_SETTINGS));
      handleSettingsResponse(res);
    } catch (err: any) {
      setApplyState('error');
      setStatusMessage(err.message || 'Failed to reset settings.');
    } finally {
      refreshSettings();
    }
  }, [handleSettingsResponse, refreshSettings]);

  // Handler: controlled vision restart (applies a pending imgsz change)
  const handleRestartVision = useCallback(async () => {
    setApplyState('pending');
    setStatusMessage(null);
    try {
      const res = await restartVision();
      setApplyState('warning');
      setStatusMessage(res.message || 'Vision process is restarting.');
      setRestartRequired(false);
    } catch (err: any) {
      setApplyState('error');
      setStatusMessage(err.message || 'Vision restart request failed.');
    }
  }, []);

  const pendingRestart = settingsInfo?.pendingRestart ?? {};
  const restartPending = restartRequired || Object.keys(pendingRestart).length > 0;

  return (
    <div className="dashboard-root">
      {/* Top Industrial Header with Backend & PLC Status */}
      <Header
        plcStatus={plcStatus}
        connectionStatus={connectionStatus}
        streamState={displayStreamState}
        username={username}
        onLogout={onLogout}
      />

      {/* Main Single-Screen Dashboard Grid */}
      <main className="dashboard-main-grid">
        {/* Left Column: Live Camera Monitor & Stream Controls */}
        <section className="dashboard-col-left">
          <CameraFeed
            balls={balls}
            metrics={metrics}
            plcStatus={plcStatus}
            qualifyingCount={qualifyingCount}
            requiredCount={requiredCount}
            minDiameterMm={minDiameterMm}
            conditionState={conditionState}
            invalidReason={invalidReason}
            isPlaying={isPlaying}
            streamState={displayStreamState}
            onTogglePlay={handleTogglePlay}
            onResetBalls={handleResetBuffers}
          />

          <PerformanceMetrics
            metrics={metrics}
            streamState={displayStreamState}
          />
        </section>

        {/* Right Column: Summaries, PLC Status, Active Balls Table, and Settings */}
        <section className="dashboard-col-right">
          {/* Top Row: Detection Summary & Quorum Banner */}
          <DetectionSummary
            totalBalls={totalCount}
            qualifyingCount={qualifyingCount}
            requiredCount={requiredCount}
            minDiameterMm={minDiameterMm}
            conditionState={conditionState}
            invalidReason={invalidReason}
            confirmFrames={confirmFrames}
            plcStatus={plcStatus}
            streamState={displayStreamState}
          />

          {/* Middle Row: Siemens PLC Status (as reported by the PLC writer; no UI-side override) */}
          <PLCStatusPanel
            plcStatus={plcStatus}
            streamState={displayStreamState}
          />

          {/* Inspection Settings (Numeric Inputs & Live Pipeline Confirmation) */}
          <InspectionSettingsPanel
            settings={settings}
            cameraReadbackUs={cameraReadbackUs}
            cameraReadbackVerified={cameraReadbackVerified}
            hardwareConnected={Boolean(settingsInfo?.hardwareConnected && telemetry && !telemetry.isStale && telemetry.metrics.cameraFps > 0)}
            runtimeMode={settingsInfo?.runtimeMode ?? null}
            fixedByStartCommand={settingsInfo?.fixedByStartCommand ?? []}
            pendingRestart={pendingRestart}
            applyState={applyState}
            statusMessage={statusMessage}
            restartRequired={restartPending}
            onApplySettings={handleApplySettings}
            onResetSettings={handleResetSettings}
            onRestartVision={handleRestartVision}
          />
        </section>
      </main>

      {/* Industrial Footer Bar */}
      <footer className="dashboard-footer">
        <div className="footer-left">
          <span className="footer-label font-mono">STATUS:</span>
          <span
            className={`font-mono ${
              streamState === 'live'
                ? 'text-neon'
                : streamState === 'waiting'
                ? 'text-amber'
                : streamState === 'stale'
                ? 'text-amber'
                : 'text-red'
            }`}
          >
            {streamState === 'waiting'
              ? 'WAITING FOR DATA'
              : streamState === 'live'
              ? `LIVE TELEMETRY STREAM [FRAME #${sequenceId ?? 'N/A'}]`
              : streamState === 'stale'
              ? 'WARNING: TELEMETRY STREAM STALE (>2.5s) [LAST RECEIVED, NOT LIVE]'
              : 'BACKEND OFFLINE, TELEMETRY UNAVAILABLE [NOT LIVE]'}
          </span>
        </div>
        <div className="footer-center">
          <span className="footer-dim font-mono">
            BACKEND: {BACKEND_HTTP_URL} | TARGET PLC: 192.168.10.2:502 [MODBUS TCP] | HIKROBOT GIGE: 192.168.10.10
          </span>
        </div>
        <div className="footer-right">
          <span className="footer-dim font-mono">
            {streamState === 'live'
              ? 'FASTAPI TELEMETRY BACKEND'
              : streamState === 'waiting'
              ? 'AWAITING TELEMETRY'
              : 'OFFLINE / FROZEN'}
          </span>
        </div>
      </footer>
    </div>
  );
};

export default App;
