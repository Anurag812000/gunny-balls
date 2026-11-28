import React from 'react';
import { Cpu, CheckCircle2, XCircle, AlertCircle, HelpCircle } from 'lucide-react';
import type { PLCStatus, TelemetryStreamState } from '../types';

interface PLCStatusPanelProps {
  plcStatus: PLCStatus | null;
  streamState: TelemetryStreamState;
}

const READBACK_TEXT: Record<string, string> = {
  VERIFIED: 'VERIFIED (FC03 read matched)',
  MISMATCH: 'MISMATCH (register differs)',
  READ_FAILED: 'READ FAILED',
  ACTIVE_AFTER_EACH_WRITE: 'ENABLED (no read yet)',
  NOT_POLLED_IN_LIVE_LOOP: 'NOT POLLED',
};

/**
 * Shows the PLC writer's own report. Three values are kept separate:
 *  - requested: what the authoritative condition asks for (1 = condition TRUE, else 0)
 *  - acknowledged: the last value the PLC confirmed in its FC06 response (null = unknown)
 *  - read-back: the register value read back with FC03 after a write (only if enabled)
 */
export const PLCStatusPanel: React.FC<PLCStatusPanelProps> = ({ plcStatus, streamState }) => {
  const hasData = plcStatus !== null && streamState !== 'waiting';
  const live = streamState === 'live';
  const mode = plcStatus?.writeMode ?? null;
  const writesActive = mode === 'LIVE';
  const confirmed = hasData ? plcStatus.outputState : null;
  const isHigh = confirmed === 1;
  const linked = hasData && plcStatus.connected && writesActive;

  const modeBadge = !hasData
    ? { cls: 'badge-amber', text: 'UNAVAILABLE' }
    : mode === 'LIVE'
    ? plcStatus.connected
      ? { cls: 'badge-tech', text: 'HARDWARE LINKED' }
      : { cls: 'badge-amber', text: 'LIVE, DISCONNECTED' }
    : mode === 'DRY_RUN'
    ? { cls: 'badge-mock', text: 'DRY-RUN, WRITES DISABLED' }
    : mode === 'SIMULATION'
    ? { cls: 'badge-mock', text: 'SIMULATION ONLY' }
    : mode === 'DISABLED'
    ? { cls: 'badge-mock', text: 'TRIGGER DISABLED' }
    : plcStatus.simulationMode
    ? { cls: 'badge-mock', text: 'SIMULATION ONLY' }
    : { cls: 'badge-amber', text: 'MODE UNKNOWN' };

  const notLiveTag = hasData && !live ? ' [NOT LIVE]' : '';

  return (
    <div className="panel-container plc-panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <Cpu size={16} className="text-neon" />
          <h3 className="panel-title">SIEMENS S7-1200 MODBUS TCP</h3>
          <span className={`badge ${modeBadge.cls}`}>{modeBadge.text}</span>
        </div>
        {streamState === 'waiting' && (
          <span className="status-tag tag-offline">
            PLC UNAVAILABLE
          </span>
        )}
        {live && (
          <span className={`status-tag ${linked ? 'tag-online' : 'tag-amber'}`}>
            {linked
              ? `CONNECTED (${plcStatus?.host}:${plcStatus?.port})`
              : writesActive
              ? 'NOT CONNECTED'
              : 'NO HARDWARE WRITES'}
          </span>
        )}
        {streamState !== 'waiting' && !live && (
          <span className="status-tag tag-offline">
            LAST RECEIVED, NOT LIVE
          </span>
        )}
      </div>

      <div className="plc-main-grid">
        {/* Acknowledged register value (what the PLC confirmed), with the requested value next to it */}
        <div className={`plc-state-box ${isHigh ? 'plc-state-high' : 'plc-state-low'}`}>
          <div className="plc-state-label-row">
            <span className="plc-reg-tag font-mono">
              HOLDING REGISTER {hasData ? plcStatus.registerAddress : 'N/A'}
            </span>
            <span className="plc-unit-tag font-mono">
              UNIT ID: {hasData ? plcStatus.unitId : 'N/A'}
            </span>
          </div>

          <div className="plc-output-value-row">
            <div className={`plc-beacon ${isHigh && live ? 'beacon-pulse-neon' : ''}`}>
              {!hasData || confirmed === null ? (
                <HelpCircle size={24} className="text-gray" />
              ) : isHigh ? (
                <CheckCircle2 size={24} />
              ) : (
                <XCircle size={24} />
              )}
            </div>
            <div className="plc-output-text">
              <span className="output-level-number font-mono">
                ACKNOWLEDGED: {confirmed === null ? 'N/A' : confirmed}
                {notLiveTag}
              </span>
              <span className="output-level-desc">
                {!hasData
                  ? 'TELEMETRY UNAVAILABLE, NO CURRENT STATE'
                  : `REQUESTED: ${plcStatus.desiredState}` +
                    (confirmed === null
                      ? writesActive
                        ? ', NOT CONFIRMED BY PLC'
                        : ', NOT WRITTEN (NO HARDWARE WRITES)'
                      : plcStatus.inSync === false
                      ? ', NOT IN SYNC'
                      : ', IN SYNC') +
                    (mode === 'SIMULATION' ? ' (SIMULATED)' : '')}
              </span>
            </div>
          </div>
        </div>

        {/* Network & Protocol Info (all values reported by the PLC writer) */}
        <div className="plc-meta-list">
          <div className="meta-row">
            <span className="meta-label">PLC Endpoint:</span>
            <span className="meta-value font-mono text-neon">
              {hasData ? `${plcStatus.host}:${plcStatus.port}` : 'UNAVAILABLE'}
            </span>
          </div>

          <div className="meta-row">
            <span className="meta-label">Write Mode:</span>
            <span className={`meta-value font-mono ${writesActive ? 'text-neon' : 'text-amber'}`}>
              {hasData ? mode ?? (plcStatus.simulationMode ? 'SIMULATION' : 'UNKNOWN') : 'N/A'}, Modbus TCP FC06
            </span>
          </div>

          <div className="meta-row">
            <span className="meta-label">Hardware Link:</span>
            <span className={`meta-value font-mono ${linked ? 'text-neon' : 'text-amber'}`}>
              {!hasData ? 'N/A' : linked ? 'CONNECTED' : writesActive ? 'NOT CONNECTED' : 'NOT USED (NO HARDWARE WRITES)'}
              {notLiveTag}
            </span>
          </div>

          <div className="meta-row">
            <span className="meta-label">Last Write:</span>
            <span
              className={`meta-value font-mono ${
                hasData && plcStatus.lastWriteOk === false ? 'text-red' : 'text-gray'
              }`}
            >
              {!hasData || plcStatus.lastWriteOk === null
                ? 'N/A'
                : plcStatus.lastWriteOk
                ? `OK${plcStatus.lastWriteAgeSec !== null ? ` (${plcStatus.lastWriteAgeSec.toFixed(1)} s ago)` : ''}`
                : `FAILED: ${plcStatus.lastWriteError ?? 'unknown error'}`}
              {notLiveTag}
            </span>
          </div>

          <div className="meta-row">
            <span className="meta-label">Read-Back (FC03):</span>
            <span
              className={`meta-value font-mono ${
                hasData && plcStatus.readBackStatus === 'VERIFIED'
                  ? 'text-neon'
                  : hasData && (plcStatus.readBackStatus === 'MISMATCH' || plcStatus.readBackStatus === 'READ_FAILED')
                  ? 'text-red'
                  : 'text-gray'
              }`}
            >
              {hasData
                ? `${READBACK_TEXT[plcStatus.readBackStatus] ?? plcStatus.readBackStatus}` +
                  (plcStatus.registerReadBack !== null && plcStatus.registerReadBack !== undefined
                    ? `, value ${plcStatus.registerReadBack}`
                    : '')
                : 'N/A'}
            </span>
          </div>

          <div className="meta-row">
            <span className="meta-label">Writes OK / Failed:</span>
            <span className="meta-value font-mono text-white">
              {hasData ? `${plcStatus.totalTriggersSent} / ${plcStatus.writeFailures ?? 'N/A'}` : 'N/A'}
            </span>
          </div>
        </div>
      </div>

      <div className="plc-disclaimer-strip">
        <AlertCircle size={13} className="text-amber" />
        <span className="font-mono text-amber">
          {!hasData
            ? 'PLC state unknown: no telemetry from the vision process.'
            : writesActive
            ? `LIVE: values are written to holding register ${plcStatus.registerAddress}. ACKNOWLEDGED = PLC FC06 response, not machine feedback.`
            : `No physical PLC writes (${mode ?? 'mode unknown'}). Requested values are NOT sent to the S7-1200.`}
        </span>
      </div>
    </div>
  );
};
