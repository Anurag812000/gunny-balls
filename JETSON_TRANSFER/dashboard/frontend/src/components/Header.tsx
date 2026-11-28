import React, { useState, useEffect } from 'react';
import { Cpu, Radio, Server, RefreshCw, AlertTriangle, WifiOff, LogOut } from 'lucide-react';
import logoUrl from '../assets/janyu-logo.png';
import type { PLCStatus, ConnectionStatus, TelemetryStreamState } from '../types';

interface HeaderProps {
  plcStatus: PLCStatus | null;
  connectionStatus: ConnectionStatus;
  streamState: TelemetryStreamState;
  username?: string | null;
  onLogout?: () => void;
}

/** PLC chip text/colour from the writer's reported mode and link (never inferred from configuration). */
function plcChip(plc: PLCStatus): { text: string; cls: string } {
  switch (plc.writeMode) {
    case 'LIVE':
      return plc.connected
        ? { text: plc.lastWriteOk === false ? 'LIVE, LAST WRITE FAILED' : 'LIVE (CONNECTED)', cls: plc.lastWriteOk === false ? 'text-red' : 'text-neon' }
        : { text: 'LIVE, NOT CONNECTED', cls: 'text-red' };
    case 'DRY_RUN':
      return { text: 'DRY-RUN (WRITES DISABLED)', cls: 'text-amber' };
    case 'SIMULATION':
      return { text: 'SIMULATION (NO HW)', cls: 'text-amber' };
    case 'DISABLED':
      return { text: 'TRIGGER DISABLED', cls: 'text-gray' };
    default:
      return plc.connected && !plc.simulationMode
        ? { text: 'CONNECTED', cls: 'text-neon' }
        : { text: 'NOT CONNECTED / SIMULATION', cls: 'text-amber' };
  }
}

export const Header: React.FC<HeaderProps> = ({
  plcStatus,
  connectionStatus,
  streamState,
  username,
  onLogout,
}) => {
  const [currentTime, setCurrentTime] = useState<string>('');

  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      setCurrentTime(
        now.toTimeString().split(' ')[0] +
          '.' +
          String(now.getMilliseconds()).padStart(3, '0').slice(0, 2)
      );
    };
    updateTime();
    const interval = setInterval(updateTime, 100);
    return () => clearInterval(interval);
  }, []);

  const chip = plcStatus ? plcChip(plcStatus) : null;

  return (
    <header className="dashboard-header">
      <div className="header-brand">
        <div className="brand-logo-plate">
          <img src={logoUrl} alt="Janyu Tech" className="brand-logo" />
        </div>
        <div className="brand-text">
          <div className="brand-title-row">
            <h1 className="brand-title">GUNNY BALLS VISION INSPECTION</h1>
            {streamState === 'waiting' && (
              <span className="badge badge-waiting animate-pulse">WAITING FOR DATA</span>
            )}
            {streamState === 'live' && (
              <span className="badge badge-tech">LIVE TELEMETRY</span>
            )}
            {streamState === 'stale' && (
              <span className="badge badge-stale animate-pulse">DATA STALE, NOT LIVE</span>
            )}
            {streamState === 'disconnected' && (
              <span className="badge badge-offline">BACKEND OFFLINE, NO DATA</span>
            )}
          </div>
          <p className="brand-subtitle">
            HIKROBOT GigE camera 192.168.10.10, Siemens S7-1200 PLC 192.168.10.2
          </p>
        </div>
      </div>

      <div className="header-status-group">
        {/* 1. Backend Service Connection State */}
        {connectionStatus === 'connected' && (
          <div className="status-chip chip-backend-online">
            <Server size={14} className="text-neon" />
            <span className="chip-label">BACKEND:</span>
            <span className="chip-value text-neon">ONLINE (WS)</span>
          </div>
        )}
        {connectionStatus === 'connecting' && (
          <div className="status-chip chip-backend-connecting">
            <RefreshCw size={14} className="text-amber animate-spin" />
            <span className="chip-label">BACKEND:</span>
            <span className="chip-value text-amber">CONNECTING...</span>
          </div>
        )}
        {(connectionStatus === 'disconnected' || connectionStatus === 'stale') && (
          <div className="status-chip chip-backend-disconnected">
            <WifiOff size={14} className="text-red" />
            <span className="chip-label">BACKEND:</span>
            <span className="chip-value text-red">DISCONNECTED</span>
          </div>
        )}

        {/* 2. Vision Data Stream Availability (Strictly separated from backend connection) */}
        {streamState === 'waiting' && (
          <div className="status-chip chip-stream-waiting">
            <Radio size={14} className="text-amber animate-pulse" />
            <span className="chip-label">TELEMETRY:</span>
            <span className="chip-value text-amber">WAITING FOR DATA</span>
          </div>
        )}
        {streamState === 'live' && (
          <div className="status-chip chip-stream-live">
            <Radio size={14} className="text-neon animate-pulse" />
            <span className="chip-label">TELEMETRY:</span>
            <span className="chip-value text-neon">LIVE</span>
          </div>
        )}
        {streamState === 'stale' && (
          <div className="status-chip chip-stream-stale">
            <AlertTriangle size={14} className="text-amber animate-pulse" />
            <span className="chip-label">TELEMETRY:</span>
            <span className="chip-value text-amber">DATA STALE (&gt;2.5s)</span>
          </div>
        )}
        {streamState === 'disconnected' && (
          <div className="status-chip chip-stream-disconnected">
            <AlertTriangle size={14} className="text-red" />
            <span className="chip-label">TELEMETRY:</span>
            <span className="chip-value text-red">NO DATA</span>
          </div>
        )}

        {/* 3. PLC Hardware Status */}
        <div className="status-chip">
          <Radio
            size={14}
            className={streamState === 'live' && chip ? chip.cls : 'text-gray'}
          />
          <span className="chip-label">PLC {plcStatus ? `${plcStatus.host}:${plcStatus.port}` : '192.168.10.2:502'}:</span>
          {streamState === 'waiting' || !plcStatus || !chip ? (
            <span className="chip-value text-gray font-mono">UNAVAILABLE</span>
          ) : streamState === 'live' ? (
            <span className={`chip-value font-mono ${chip.cls}`}>{chip.text}</span>
          ) : (
            <span className="chip-value text-red font-mono">{chip.text} [NOT LIVE]</span>
          )}
        </div>

        <div className="status-chip chip-hardware">
          <Cpu size={14} />
          <span className="chip-label">ENGINE:</span>
          <span className="chip-value font-mono">NVIDIA JETSON</span>
        </div>

        <div className="status-chip chip-clock">
          <span className="chip-label">TIME:</span>
          <span className="chip-value font-mono">{currentTime || '00:00:00'}</span>
        </div>

        {onLogout && (
          <button type="button" className="header-logout" onClick={onLogout} aria-label="Log out" title={username ? `Logged in as ${username}` : 'Log out'}>
            <LogOut size={14} />
            <span className="font-mono logout-text">LOGOUT</span>
          </button>
        )}
      </div>
    </header>
  );
};
