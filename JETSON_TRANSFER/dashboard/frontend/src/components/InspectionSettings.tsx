import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { Sliders, RotateCcw, AlertCircle, CheckCircle, RefreshCw, AlertTriangle } from 'lucide-react';
import type { InspectionSettings } from '../types';

interface InspectionSettingsProps {
  settings: InspectionSettings;
  confirmedSettings?: InspectionSettings | null;
  cameraReadbackUs?: number | null;
  cameraReadbackVerified?: boolean | null;
  hardwareConnected?: boolean;
  runtimeMode?: string | null;
  fixedByStartCommand?: string[];
  pendingRestart?: Record<string, number>;
  applyState?: 'idle' | 'pending' | 'success' | 'warning' | 'error';
  statusMessage?: string | null;
  restartRequired?: boolean;
  onApplySettings: (newSettings: Partial<InspectionSettings>) => Promise<void> | void;
  onResetSettings: () => void;
  onRestartVision?: () => Promise<void> | void;
}

// Backend setting keys -> operator labels (for start-command / pending notes)
const SETTING_LABELS: Record<string, string> = {
  exposure_us: 'exposure',
  gain_db: 'gain',
  conf_threshold: 'confidence',
  iou_threshold: 'IoU',
  imgsz: 'image size',
  required_balls: 'required balls',
  min_diameter_mm: 'min diameter',
};

interface DraftState {
  exposureUs: string;
  gainDb: string;
  requiredBalls: string;
  minDiameterMm: string;
  confThreshold: string;
  iouThreshold: string;
  imgsz: string;
}

interface ErrorState {
  exposureUs?: string;
  gainDb?: string;
  requiredBalls?: string;
  minDiameterMm?: string;
  confThreshold?: string;
  iouThreshold?: string;
  imgsz?: string;
}

export const InspectionSettingsPanel: React.FC<InspectionSettingsProps> = ({
  settings,
  cameraReadbackUs,
  cameraReadbackVerified,
  hardwareConnected = false,
  runtimeMode = null,
  fixedByStartCommand = [],
  pendingRestart = {},
  applyState = 'idle',
  statusMessage,
  restartRequired = false,
  onApplySettings,
  onResetSettings,
  onRestartVision,
}) => {
  // Local string draft values allow smooth typing without applying partially typed numbers
  const [draft, setDraft] = useState<DraftState>({
    exposureUs: String(settings.exposureUs ?? 35000),
    gainDb: String(settings.gainDb ?? 3.0),
    requiredBalls: String(settings.requiredBalls ?? 5),
    minDiameterMm: String(settings.minDiameterMm ?? 40.0),
    confThreshold: String(settings.confThreshold ?? 0.10),
    iouThreshold: String(settings.iouThreshold ?? 0.68),
    imgsz: String(settings.imgsz ?? 512),
  });

  const [errors, setErrors] = useState<ErrorState>({});
  const [hasUserEdited, setHasUserEdited] = useState<boolean>(false);

  // Synchronize draft when incoming settings prop updates (and user has not edited dirty state)
  useEffect(() => {
    if (!hasUserEdited) {
      setDraft({
        exposureUs: String(settings.exposureUs ?? 35000),
        gainDb: String(settings.gainDb ?? 3.0),
        requiredBalls: String(settings.requiredBalls ?? 5),
        minDiameterMm: String(settings.minDiameterMm ?? 40.0),
        confThreshold: String(settings.confThreshold ?? 0.10),
        iouThreshold: String(settings.iouThreshold ?? 0.68),
        imgsz: String(settings.imgsz ?? 512),
      });
      setErrors({});
    }
  }, [settings, hasUserEdited]);

  // Validation logic derived from verified camera and model capabilities
  const validateField = useCallback((field: keyof DraftState, valStr: string): string | undefined => {
    if (valStr.trim() === '') {
      return 'Value is required';
    }
    const val = Number(valStr);
    if (!Number.isFinite(val)) {
      return 'Must be a valid finite number';
    }

    switch (field) {
      case 'exposureUs':
        if (!Number.isInteger(val)) return 'Exposure must be an integer';
        if (val < 1000 || val > 1000000) return 'Range: 1,000 to 1,000,000 µs';
        break;
      case 'gainDb':
        if (val < 0.0 || val > 12.0) return 'Range: 0.0 to 12.0 dB';
        break;
      case 'requiredBalls':
        if (!Number.isInteger(val)) return 'Quorum must be an integer';
        if (val < 1 || val > 10) return 'Range: 1 to 10 balls';
        break;
      case 'minDiameterMm':
        if (val < 20.0 || val > 60.0) return 'Range: 20.0 to 60.0 mm';
        break;
      case 'confThreshold':
        if (val < 0.05 || val > 0.50) return 'Range: 0.05 to 0.50';
        break;
      case 'iouThreshold':
        if (val < 0.40 || val > 0.90) return 'Range: 0.40 to 0.90';
        break;
      case 'imgsz':
        if (!Number.isInteger(val)) return 'Resolution must be an integer';
        if (val < 320 || val > 1280) return 'Range: 320 to 1280 px';
        if (val % 32 !== 0) return 'Must be a multiple of 32 (e.g. 512, 640)';
        break;
    }
    return undefined;
  }, []);

  const handleChange = useCallback((field: keyof DraftState, value: string) => {
    setHasUserEdited(true);
    setDraft((prev) => ({ ...prev, [field]: value }));
    const err = validateField(field, value);
    setErrors((prev) => ({ ...prev, [field]: err }));
  }, [validateField]);

  const handlePreset = useCallback((field: keyof DraftState, value: number) => {
    setHasUserEdited(true);
    const strVal = String(value);
    setDraft((prev) => ({ ...prev, [field]: strVal }));
    const err = validateField(field, strVal);
    setErrors((prev) => ({ ...prev, [field]: err }));
  }, [validateField]);

  const hasErrors = useMemo(() => {
    return Object.values(errors).some((e) => Boolean(e));
  }, [errors]);

  const isDirty = useMemo(() => {
    const exp = Number(draft.exposureUs);
    const gain = Number(draft.gainDb);
    const req = Number(draft.requiredBalls);
    const dia = Number(draft.minDiameterMm);
    const conf = Number(draft.confThreshold);
    const iou = Number(draft.iouThreshold);
    const img = Number(draft.imgsz);

    return (
      exp !== settings.exposureUs ||
      gain !== settings.gainDb ||
      req !== settings.requiredBalls ||
      dia !== settings.minDiameterMm ||
      conf !== settings.confThreshold ||
      iou !== settings.iouThreshold ||
      img !== (settings.imgsz ?? 512)
    );
  }, [draft, settings]);

  const handleApply = useCallback(() => {
    if (hasErrors) return;

    const payload: Partial<InspectionSettings> = {
      exposureUs: Math.round(Number(draft.exposureUs)),
      gainDb: Math.round(Number(draft.gainDb) * 10) / 10,
      requiredBalls: Math.round(Number(draft.requiredBalls)),
      minDiameterMm: Math.round(Number(draft.minDiameterMm) * 10) / 10,
      confThreshold: Math.round(Number(draft.confThreshold) * 100) / 100,
      iouThreshold: Math.round(Number(draft.iouThreshold) * 100) / 100,
      imgsz: Math.round(Number(draft.imgsz)),
    };

    onApplySettings(payload);
    setHasUserEdited(false);
  }, [draft, hasErrors, onApplySettings]);

  const handleReset = useCallback(() => {
    setHasUserEdited(false);
    setErrors({});
    onResetSettings();
  }, [onResetSettings]);

  const isApplying = applyState === 'pending';

  return (
    <div className="panel-container settings-panel">
      {/* Header with Title, Status Badge, and Action Buttons */}
      <div className="panel-header">
        <div className="panel-title-group">
          <Sliders size={16} className="text-neon" />
          <h3 className="panel-title">INSPECTION PARAMETERS</h3>
          {hardwareConnected ? (
            <span className="badge badge-live" title="Physical GigE camera control is active">
              HARDWARE CONNECTED, LIVE CONTROL
            </span>
          ) : runtimeMode === 'LIVE_INTEGRATED' ? (
            <span className="badge badge-mock" title="Vision pipeline is running but the camera is not delivering live frames">
              PIPELINE RUNNING, CAMERA NOT LIVE
            </span>
          ) : (
            <span className="badge badge-mock" title="Vision process not reachable: values shown are the last reported, not live">
              VISION OFFLINE, VALUES NOT LIVE
            </span>
          )}
        </div>
        <div className="panel-actions-group">
          <button
            type="button"
            className="btn-apply-settings"
            onClick={handleApply}
            disabled={!isDirty || hasErrors || isApplying}
            title={hasErrors ? 'Fix errors before applying' : isDirty ? 'Apply changes live' : 'No changes to apply'}
          >
            {isApplying ? <RefreshCw size={12} className="spin" /> : <CheckCircle size={12} />}
            <span>{isApplying ? 'APPLYING...' : 'APPLY SETTINGS'}</span>
          </button>
          <button
            type="button"
            className="btn-reset-settings"
            onClick={handleReset}
            disabled={isApplying}
            title="Reset to Baseline Factory Defaults"
          >
            <RotateCcw size={12} />
            <span>RESET DEFAULTS</span>
          </button>
        </div>
      </div>

      {/* Observable Application Confirmation State Banner */}
      {applyState === 'pending' && (
        <div className="settings-status-banner banner-pending">
          <RefreshCw size={14} className="spin text-amber" />
          <span>Applying parameter updates to running vision pipeline...</span>
        </div>
      )}
      {applyState === 'success' && (
        <div className="settings-status-banner banner-success">
          <CheckCircle size={14} className="text-neon" />
          <span>
            {statusMessage || 'Settings successfully applied and verified by active pipeline.'}
          </span>
        </div>
      )}
      {applyState === 'warning' && (
        <div className="settings-status-banner banner-pending">
          <AlertTriangle size={14} className="text-amber" />
          <span>{statusMessage || 'Settings saved but not applied to the running pipeline.'}</span>
        </div>
      )}
      {restartRequired && (
        <div className="settings-status-banner banner-pending">
          <AlertTriangle size={14} className="text-amber" />
          <span>
            Restart required: {Object.entries(pendingRestart).map(([k, v]) => `${SETTING_LABELS[k] ?? k} ${v}`).join(', ') || 'pending change'}
            {' '}is saved but not active yet (running image size: {settings.imgsz ?? 512} px).
          </span>
          {onRestartVision && (
            <button
              type="button"
              className="btn-reset-settings"
              onClick={() => onRestartVision()}
              disabled={isApplying}
              title="Controlled restart of the vision process (PLC output goes to 0 while it restarts)"
            >
              <RefreshCw size={12} />
              <span>RESTART VISION</span>
            </button>
          )}
        </div>
      )}
      {fixedByStartCommand.length > 0 && (
        <div className="setting-meta-info" style={{ padding: '4px 12px' }}>
          Set by the vision start command (changes apply live but revert on restart):{' '}
          {fixedByStartCommand.map((k) => SETTING_LABELS[k] ?? k).join(', ')}
        </div>
      )}
      {applyState === 'error' && (
        <div className="settings-status-banner banner-error">
          <AlertCircle size={14} className="text-red" />
          <span>{statusMessage || 'Failed to apply settings. Please check parameters and camera status.'}</span>
        </div>
      )}

      {/* Grid of Numeric Inputs (Zero Range Sliders) */}
      <div className="settings-grid">
        {/* 1. Camera Exposure (Integer microseconds) */}
        <div className="setting-control-group">
          <div className="setting-label-row">
            <span className="setting-label">CAMERA EXPOSURE</span>
            <div className="setting-status-pills">
              <span className="setting-value font-mono text-neon">
                {settings.exposureUs} &micro;s
              </span>
              {cameraReadbackUs !== undefined && cameraReadbackUs !== null && (
                <span
                  className="settings-readback-tag font-mono"
                  title="Confirmed hardware register readback"
                >
                  Readback: {cameraReadbackUs.toFixed(0)} &micro;s
                  {cameraReadbackVerified ? ' [OK]' : ' [UNVERIFIED]'}
                </span>
              )}
            </div>
          </div>
          <div className="setting-input-wrap">
            <input
              type="number"
              id="input-exposure-us"
              min="1000"
              max="1000000"
              step="1000"
              value={draft.exposureUs}
              onChange={(e) => handleChange('exposureUs', e.target.value)}
              className={`custom-numeric-input ${errors.exposureUs ? 'input-error' : ''}`}
              placeholder="35000"
              disabled={isApplying}
            />
            <span className="setting-input-unit">&micro;s</span>
          </div>
          {errors.exposureUs ? (
            <div className="setting-error-text">{errors.exposureUs}</div>
          ) : (
            <div className="setting-meta-info">
              HIKROBOT Hardware Exposure [1,000 to 1,000,000 &micro;s | Step: 1000]
            </div>
          )}
          <div className="setting-quick-buttons">
            <button
              type="button"
              className={`btn-quick ${draft.exposureUs === '18000' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('exposureUs', 18000)}
              disabled={isApplying}
            >
              18000 &micro;s
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.exposureUs === '35000' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('exposureUs', 35000)}
              disabled={isApplying}
            >
              35000 &micro;s (DEFAULT)
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.exposureUs === '45000' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('exposureUs', 45000)}
              disabled={isApplying}
            >
              45000 &micro;s
            </button>
          </div>
        </div>

        {/* 2. Analog Gain (Decimal dB, step 0.1) */}
        <div className="setting-control-group">
          <div className="setting-label-row">
            <span className="setting-label">ANALOG GAIN</span>
            <span className="setting-value font-mono text-neon">
              {settings.gainDb.toFixed(1)} dB
            </span>
          </div>
          <div className="setting-input-wrap">
            <input
              type="number"
              id="input-gain-db"
              min="0.0"
              max="12.0"
              step="0.1"
              value={draft.gainDb}
              onChange={(e) => handleChange('gainDb', e.target.value)}
              className={`custom-numeric-input ${errors.gainDb ? 'input-error' : ''}`}
              placeholder="3.0"
              disabled={isApplying}
            />
            <span className="setting-input-unit">dB</span>
          </div>
          {errors.gainDb ? (
            <div className="setting-error-text">{errors.gainDb}</div>
          ) : (
            <div className="setting-meta-info">
              HIKROBOT Hardware Gain [0.0 to 12.0 dB | Step: 0.1]
            </div>
          )}
          <div className="setting-quick-buttons">
            <button
              type="button"
              className={`btn-quick ${draft.gainDb === '0' || draft.gainDb === '0.0' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('gainDb', 0.0)}
              disabled={isApplying}
            >
              0.0 dB
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.gainDb === '3' || draft.gainDb === '3.0' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('gainDb', 3.0)}
              disabled={isApplying}
            >
              3.0 dB (DEFAULT)
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.gainDb === '6' || draft.gainDb === '6.0' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('gainDb', 6.0)}
              disabled={isApplying}
            >
              6.0 dB
            </button>
          </div>
        </div>

        {/* 3. Required Balls Quorum (Integer count) */}
        <div className="setting-control-group">
          <div className="setting-label-row">
            <span className="setting-label">REQUIRED BALLS (QUORUM)</span>
            <span className="setting-value font-mono text-neon">
              {settings.requiredBalls} BALLS
            </span>
          </div>
          <div className="setting-input-wrap">
            <input
              type="number"
              id="input-required-balls"
              min="1"
              max="10"
              step="1"
              value={draft.requiredBalls}
              onChange={(e) => handleChange('requiredBalls', e.target.value)}
              className={`custom-numeric-input ${errors.requiredBalls ? 'input-error' : ''}`}
              placeholder="5"
              disabled={isApplying}
            />
            <span className="setting-input-unit">BALLS</span>
          </div>
          {errors.requiredBalls ? (
            <div className="setting-error-text">{errors.requiredBalls}</div>
          ) : (
            <div className="setting-meta-info">
              Target Quorum Count for S7-1200 Modbus Output [1 to 10]
            </div>
          )}
          <div className="setting-quick-buttons">
            <button
              type="button"
              className={`btn-quick ${draft.requiredBalls === '3' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('requiredBalls', 3)}
              disabled={isApplying}
            >
              3 BALLS
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.requiredBalls === '5' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('requiredBalls', 5)}
              disabled={isApplying}
            >
              5 BALLS (DEFAULT)
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.requiredBalls === '7' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('requiredBalls', 7)}
              disabled={isApplying}
            >
              7 BALLS
            </button>
          </div>
        </div>

        {/* 4. Minimum Ball Diameter (Decimal mm, step 0.5) */}
        <div className="setting-control-group">
          <div className="setting-label-row">
            <span className="setting-label">MINIMUM DIAMETER</span>
            <span className="setting-value font-mono text-neon">
              {settings.minDiameterMm.toFixed(1)} mm
            </span>
          </div>
          <div className="setting-input-wrap">
            <input
              type="number"
              id="input-min-diameter-mm"
              min="20.0"
              max="60.0"
              step="0.5"
              value={draft.minDiameterMm}
              onChange={(e) => handleChange('minDiameterMm', e.target.value)}
              className={`custom-numeric-input ${errors.minDiameterMm ? 'input-error' : ''}`}
              placeholder="40.0"
              disabled={isApplying}
            />
            <span className="setting-input-unit">mm</span>
          </div>
          {errors.minDiameterMm ? (
            <div className="setting-error-text">{errors.minDiameterMm}</div>
          ) : (
            <div className="setting-meta-info">
              Calibrated Ball Qualifying Threshold [20.0 to 60.0 mm | Step: 0.5]
            </div>
          )}
          <div className="setting-quick-buttons">
            <button
              type="button"
              className={`btn-quick ${draft.minDiameterMm === '35' || draft.minDiameterMm === '35.0' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('minDiameterMm', 35.0)}
              disabled={isApplying}
            >
              35 mm
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.minDiameterMm === '40' || draft.minDiameterMm === '40.0' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('minDiameterMm', 40.0)}
              disabled={isApplying}
            >
              40 mm (REQ)
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.minDiameterMm === '45' || draft.minDiameterMm === '45.0' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('minDiameterMm', 45.0)}
              disabled={isApplying}
            >
              45 mm
            </button>
          </div>
        </div>

        {/* 5. YOLO Confidence Threshold (Decimal, step 0.01) */}
        <div className="setting-control-group">
          <div className="setting-label-row">
            <span className="setting-label">YOLO CONFIDENCE THRESHOLD</span>
            <span className="setting-value font-mono text-neon">
              {settings.confThreshold.toFixed(2)}
            </span>
          </div>
          <div className="setting-input-wrap">
            <input
              type="number"
              id="input-conf-threshold"
              min="0.05"
              max="0.50"
              step="0.01"
              value={draft.confThreshold}
              onChange={(e) => handleChange('confThreshold', e.target.value)}
              className={`custom-numeric-input ${errors.confThreshold ? 'input-error' : ''}`}
              placeholder="0.10"
              disabled={isApplying}
            />
            <span className="setting-input-unit">conf</span>
          </div>
          {errors.confThreshold ? (
            <div className="setting-error-text">{errors.confThreshold}</div>
          ) : (
            <div className="setting-meta-info">
              Inference Sensitivity [0.05 to 0.50 | Baseline: 0.10]
            </div>
          )}
          <div className="setting-quick-buttons">
            <button
              type="button"
              className={`btn-quick ${draft.confThreshold === '0.08' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('confThreshold', 0.08)}
              disabled={isApplying}
            >
              0.08
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.confThreshold === '0.1' || draft.confThreshold === '0.10' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('confThreshold', 0.10)}
              disabled={isApplying}
            >
              0.10 (DEFAULT)
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.confThreshold === '0.15' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('confThreshold', 0.15)}
              disabled={isApplying}
            >
              0.15
            </button>
          </div>
        </div>

        {/* 6. NMS IoU Threshold (Decimal, step 0.01) */}
        <div className="setting-control-group">
          <div className="setting-label-row">
            <span className="setting-label">NMS IOU THRESHOLD</span>
            <span className="setting-value font-mono text-neon">
              {settings.iouThreshold.toFixed(2)}
            </span>
          </div>
          <div className="setting-input-wrap">
            <input
              type="number"
              id="input-iou-threshold"
              min="0.40"
              max="0.90"
              step="0.01"
              value={draft.iouThreshold}
              onChange={(e) => handleChange('iouThreshold', e.target.value)}
              className={`custom-numeric-input ${errors.iouThreshold ? 'input-error' : ''}`}
              placeholder="0.68"
              disabled={isApplying}
            />
            <span className="setting-input-unit">IoU</span>
          </div>
          {errors.iouThreshold ? (
            <div className="setting-error-text">{errors.iouThreshold}</div>
          ) : (
            <div className="setting-meta-info">
              Touching / Clustered Ball Separation [0.40 to 0.90 | Baseline: 0.68]
            </div>
          )}
          <div className="setting-quick-buttons">
            <button
              type="button"
              className={`btn-quick ${draft.iouThreshold === '0.5' || draft.iouThreshold === '0.50' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('iouThreshold', 0.50)}
              disabled={isApplying}
            >
              0.50
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.iouThreshold === '0.68' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('iouThreshold', 0.68)}
              disabled={isApplying}
            >
              0.68 (DEFAULT)
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.iouThreshold === '0.75' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('iouThreshold', 0.75)}
              disabled={isApplying}
            >
              0.75
            </button>
          </div>
        </div>

        {/* 7. Image Size (imgsz, integer pixels, step 32) */}
        <div className="setting-control-group">
          <div className="setting-label-row">
            <div className="setting-label-with-badge">
              <span className="setting-label">INFERENCE IMAGE RESOLUTION</span>
              <span className="badge-restart-req" title="Requires vision pipeline service restart to reallocate CUDA tensor buffers">
                RESTART REQUIRED
              </span>
            </div>
            <span className="setting-value font-mono text-neon">
              {settings.imgsz ?? 512} px
            </span>
          </div>
          <div className="setting-input-wrap">
            <input
              type="number"
              id="input-imgsz"
              min="320"
              max="1280"
              step="32"
              value={draft.imgsz}
              onChange={(e) => handleChange('imgsz', e.target.value)}
              className={`custom-numeric-input ${errors.imgsz ? 'input-error' : ''}`}
              placeholder="512"
              disabled={isApplying}
            />
            <span className="setting-input-unit">px</span>
          </div>
          {errors.imgsz ? (
            <div className="setting-error-text">{errors.imgsz}</div>
          ) : (
            <div className="setting-meta-info">
              YOLO Input Dimension [320 to 1280 px | Step: 32 | Baseline: 512]
            </div>
          )}
          <div className="setting-quick-buttons">
            <button
              type="button"
              className={`btn-quick ${draft.imgsz === '512' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('imgsz', 512)}
              disabled={isApplying}
            >
              512 px (DEFAULT)
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.imgsz === '640' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('imgsz', 640)}
              disabled={isApplying}
            >
              640 px
            </button>
            <button
              type="button"
              className={`btn-quick ${draft.imgsz === '960' ? 'btn-quick-active' : ''}`}
              onClick={() => handlePreset('imgsz', 960)}
              disabled={isApplying}
            >
              960 px
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
