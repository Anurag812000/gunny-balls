import React from 'react';
import { CheckCircle2, AlertTriangle, ShieldCheck, Zap, Radio, XCircle } from 'lucide-react';
import type { PLCStatus, TelemetryStreamState, ConditionState } from '../types';

interface DetectionSummaryProps {
  totalBalls: number | null;
  qualifyingCount: number | null;
  requiredCount: number;
  minDiameterMm: number;
  /** Authoritative debounced condition from the vision process (drives the PLC output). */
  conditionState: ConditionState;
  invalidReason: string | null;
  confirmFrames: number;
  plcStatus: PLCStatus | null;
  streamState: TelemetryStreamState;
}

export const DetectionSummary: React.FC<DetectionSummaryProps> = ({
  totalBalls,
  qualifyingCount,
  requiredCount,
  minDiameterMm,
  conditionState,
  invalidReason,
  confirmFrames,
  plcStatus,
  streamState,
}) => {
  const hasData = streamState !== 'waiting' && conditionState !== 'UNKNOWN';
  const isInvalid = hasData && conditionState === 'INVALID';
  const conditionMet = hasData && conditionState === 'TRUE';
  const hasCount = hasData && qualifyingCount !== null;
  const progressPercent = hasCount
    ? Math.min(100, Math.round(((qualifyingCount ?? 0) / Math.max(1, requiredCount)) * 100))
    : 0;
  const debounceSteps = Math.max(1, confirmFrames);
  const metFrames = plcStatus?.consecutiveMetFrames ?? 0;
  const notLive = streamState !== 'live' && streamState !== 'waiting';
  const desired = plcStatus ? plcStatus.desiredState : null;
  const confirmed = plcStatus ? plcStatus.outputState : null;

  return (
    <div className="summary-cards-container">
      {/* Qualifying Balls Card */}
      <div
        className={`metric-card ${
          !hasData
            ? 'card-glow-idle'
            : notLive || isInvalid
            ? 'card-glow-amber'
            : conditionMet
            ? 'card-glow-neon'
            : 'card-glow-amber'
        }`}
      >
        <div className="card-header">
          <div className="card-title-group">
            <ShieldCheck
              size={16}
              className={!hasData ? 'text-gray' : conditionMet ? 'text-neon' : 'text-amber'}
            />
            <span className="card-title">QUALIFYING BALLS (&gt;{minDiameterMm.toFixed(0)}mm)</span>
          </div>
          {streamState === 'waiting' && (
            <span className="pill-badge pill-amber">WAITING FOR DATA</span>
          )}
          {streamState === 'live' && !isInvalid && (
            <span className={`pill-badge ${conditionMet ? 'pill-neon' : 'pill-amber'}`}>
              TARGET: {requiredCount}
            </span>
          )}
          {streamState === 'live' && isInvalid && (
            <span className="pill-badge pill-amber">NO CURRENT INSPECTION</span>
          )}
          {notLive && (
            <span className="pill-badge pill-amber">LAST RECEIVED, NOT LIVE</span>
          )}
        </div>

        <div className="card-main-stat">
          <div className="stat-number-wrapper">
            <span
              className={`stat-value-large ${
                !hasCount ? 'text-gray' : conditionMet ? 'text-neon' : 'text-amber'
              }`}
            >
              {hasCount ? qualifyingCount : 'N/A'}
            </span>
            <span className="stat-denominator">/ {requiredCount}</span>
          </div>

          <div className="stat-visual-meter">
            <div className="meter-label-row">
              <span className="meter-label">QUORUM SATISFACTION</span>
            </div>
            <div className="meter-track">
              <div
                className={`meter-bar ${
                  !hasCount ? '' : conditionMet ? 'meter-bar-neon' : 'meter-bar-amber'
                }`}
                style={{ width: `${progressPercent}%` }}
              ></div>
            </div>
          </div>
        </div>

        <div className="card-footer-meta">
          <span>
            Min Diameter: <strong className="text-white">&gt;{minDiameterMm.toFixed(1)} mm</strong>
          </span>
          <span>
            Total Detected:{' '}
            <strong className="text-white">{hasData && totalBalls !== null ? totalBalls : 'N/A'}</strong>
          </span>
          {notLive && (
            <>
              <span className="text-amber font-mono">[NOT LIVE]</span>
            </>
          )}
        </div>
      </div>

      {/* Authoritative Condition / PLC Trigger Card */}
      <div
        className={`metric-card ${
          !hasData ? 'card-glow-idle' : conditionMet ? 'card-glow-neon' : isInvalid ? 'card-glow-amber' : 'card-glow-idle'
        }`}
      >
        <div className="card-header">
          <div className="card-title-group">
            <Zap
              size={16}
              className={
                !hasData
                  ? 'text-gray'
                  : conditionMet
                  ? 'text-neon animate-bounce-subtle'
                  : 'text-gray'
              }
            />
            <span className="card-title">TRIGGER CONDITION</span>
          </div>
          {streamState === 'waiting' && (
            <span className="pill-badge pill-gray">UNAVAILABLE</span>
          )}
          {streamState === 'live' && (
            <span className={`pill-badge ${conditionMet ? 'pill-neon' : 'pill-gray'}`}>
              DEBOUNCE: {metFrames}/{debounceSteps} FRAMES
            </span>
          )}
          {notLive && (
            <span className="pill-badge pill-amber">LAST KNOWN, NOT LIVE</span>
          )}
        </div>

        <div className="card-main-stat">
          <div className="trigger-status-badge-container">
            {!hasData ? (
              <div className="trigger-state trigger-state-pending">
                <Radio size={24} className="text-gray animate-pulse" />
                <div className="trigger-state-text">
                  <span className="trigger-title text-gray">UNAVAILABLE</span>
                  <span className="trigger-subtitle">
                    {streamState === 'waiting'
                      ? 'Awaiting live telemetry packet from vision system'
                      : 'Publisher does not report the condition state'}
                  </span>
                </div>
              </div>
            ) : isInvalid ? (
              <div className="trigger-state trigger-state-pending">
                <XCircle size={24} className="text-red" />
                <div className="trigger-state-text">
                  <span className="trigger-title text-red">
                    INVALID: NO CURRENT INSPECTION {notLive && '[NOT LIVE]'}
                  </span>
                  <span className="trigger-subtitle">
                    {invalidReason ?? 'Inspection data unavailable'}. Condition not satisfied: PLC requested 0
                  </span>
                </div>
              </div>
            ) : conditionMet ? (
              <div className="trigger-state trigger-state-active">
                <CheckCircle2 size={24} className="text-neon" />
                <div className="trigger-state-text">
                  <span className="trigger-title text-neon">
                    CONDITION TRUE {notLive && '[NOT LIVE]'}
                  </span>
                  <span className="trigger-subtitle">
                    PLC requested 1, acknowledged: {confirmed === null ? 'not confirmed' : confirmed}
                  </span>
                </div>
              </div>
            ) : (
              <div className="trigger-state trigger-state-pending">
                <AlertTriangle size={24} className="text-amber" />
                <div className="trigger-state-text">
                  <span className="trigger-title text-amber">
                    CONDITION FALSE {notLive && '[NOT LIVE]'}
                  </span>
                  <span className="trigger-subtitle">
                    {qualifyingCount !== null && qualifyingCount < requiredCount
                      ? `Requires ${requiredCount - qualifyingCount} more ball(s) >${minDiameterMm}mm`
                      : `Confirming over ${debounceSteps} frames`}
                    {'. '}PLC requested {desired ?? 0}, acknowledged: {confirmed === null ? 'not confirmed' : confirmed}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="debounce-progress-strip">
          <span className="debounce-label">Debounce Frame Lock:</span>
          <span className="debounce-value font-mono">
            {!hasData
              ? 'N/A'
              : isInvalid
              ? 'INVALID'
              : conditionMet
              ? 'LATCHED (TRUE)'
              : `${metFrames}/${debounceSteps}`}
          </span>
        </div>
      </div>
    </div>
  );
};
