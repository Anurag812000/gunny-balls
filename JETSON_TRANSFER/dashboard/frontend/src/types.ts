export type TrackStatus = 'matched' | 'coasting';

export type ConnectionStatus = 'connecting' | 'connected' | 'stale' | 'disconnected';

export type TelemetryStreamState = 'waiting' | 'live' | 'stale' | 'disconnected';

export interface BallDetection {
  id: number;
  status: TrackStatus;
  confidence: number; // 0.0 - 1.0
  diameterMm: number; // calculated mm
  bbox: [number, number, number, number]; // [x1, y1, x2, y2]
  velocity: [number, number]; // [vx, vy]
  qualifies: boolean; // diameterMm >= minDiameter
  x: number; // center x (pan space 0-600)
  y: number; // center y (pan space 0-600)
}

export interface InspectionSettings {
  exposureUs: number; // e.g. 35000
  gainDb: number; // e.g. 3.0
  requiredBalls: number; // e.g. 5
  minDiameterMm: number; // e.g. 40.0
  confThreshold: number; // e.g. 0.10
  iouThreshold: number; // e.g. 0.68
  imgsz?: number; // e.g. 512
  maxCoastFrames: number; // e.g. 3
}

export interface TelemetryMetrics {
  cameraFps: number;
  liveFps: number;
  aiLatencyMs: number;
  aiFps: number;
  frameAgeMs: number;
  device: string;
  model: string;
  imageResolution: string;
}

export interface PLCStatus {
  connected: boolean;
  host: string;
  port: number;
  unitId: number;
  registerAddress: number;
  /** Last value the PLC acknowledged (FC06 response). null = unknown / never confirmed. */
  outputState: 0 | 1 | null;
  /** Value the authoritative condition requests (1 = condition TRUE, else 0). */
  desiredState: 0 | 1;
  /** DISABLED, DRY_RUN, SIMULATION or LIVE (null if the publisher does not report it). */
  writeMode: string | null;
  inSync: boolean | null;
  lastWriteOk: boolean | null;
  lastWriteError: string | null;
  lastWriteAgeSec: number | null;
  writeFailures: number | null;
  readBackStatus: string;
  statusMessage: string | null;
  duplicateSuppression: boolean;
  consecutiveMetFrames: number;
  consecutiveRequiredFrames: number;
  lastTriggerTimestamp: string | null;
  totalTriggersSent: number;
  simulationMode: boolean;
  computedTriggerCondition?: boolean;
  registerReadBack?: number | null;
  physicalMachineFeedback?: string;
}

// ============================================================================
// Backend Schemas (Matching FastAPI app/schemas.py)
// ============================================================================

export interface BackendBallDetection {
  id: number;
  status: TrackStatus;
  confidence: number;
  diameter_mm: number;
  bbox: [number, number, number, number];
  velocity: [number, number];
  qualifies: boolean;
  x: number;
  y: number;
}

export interface BackendPLCTelemetry {
  connected: boolean;
  host: string;
  port: number;
  unit_id: number;
  register_address: number;
  computed_trigger_condition: boolean;
  last_acknowledged_plc_write: number | null;
  register_read_back: number | null;
  register_read_back_status: string;
  physical_machine_feedback: string;
  duplicate_suppression_active: boolean;
  consecutive_met_frames: number;
  consecutive_required_frames: number;
  last_trigger_timestamp: string | null;
  total_triggers_sent: number;
  simulation_mode: boolean;
  write_mode?: string | null;
  desired_output?: number | null;
  confirmed_output?: number | null;
  in_sync?: boolean | null;
  last_write_ok?: boolean | null;
  last_write_error?: string | null;
  last_write_age_sec?: number | null;
  write_failures?: number | null;
  refresh_interval_sec?: number | null;
  status_message?: string | null;
}

export type ConditionState = 'TRUE' | 'FALSE' | 'INVALID' | 'UNKNOWN';

export interface BackendInspectionState {
  condition_state: 'TRUE' | 'FALSE' | 'INVALID';
  valid: boolean;
  invalid_reason: string | null;
  result_age_ms: number | null;
  camera_frame_age_ms: number | null;
  max_result_age_ms: number | null;
  detection_seq: number | null;
  min_diameter_mm: number | null;
  required_balls: number | null;
  confirm_frames: number | null;
  rearm_frames: number | null;
}

export interface BackendPipelineMetrics {
  camera_fps: number;
  live_fps: number;
  ai_latency_ms: number;
  ai_fps: number;
  frame_age_ms: number;
  device: string;
  model: string;
  resolution: string;
}

export interface BackendTelemetryResponse {
  timestamp: number;
  sequence_id: number;
  is_stale: boolean;
  total_balls: number | null;
  qualifying_balls: number | null;
  required_balls: number;
  quorum_met: boolean;
  balls: BackendBallDetection[];
  plc: BackendPLCTelemetry;
  metrics: BackendPipelineMetrics;
  inspection?: BackendInspectionState | null;
}

export interface BackendInspectionSettings {
  exposure_us: number;
  gain_db: number;
  required_balls: number;
  min_diameter_mm: number;
  conf_threshold: number;
  iou_threshold: number;
  imgsz?: number;
  hardware_connected: boolean;
  camera_readback_us?: number | null;
  camera_readback_verified?: boolean | null;
  runtime_mode: string;
  pending_restart?: Record<string, number>;
  fixed_by_start_command?: string[];
}

// State of the settings as reported by the backend (live pipeline or last known values)
export interface SettingsInfo {
  runtimeMode: string;
  hardwareConnected: boolean;
  cameraReadbackUs: number | null;
  cameraReadbackVerified: boolean | null;
  pendingRestart: Record<string, number>;
  fixedByStartCommand: string[];
}

export interface SettingsUpdateResponse {
  status: 'applied' | 'error' | 'partial_failure' | 'saved_pending';
  code?: string;
  message?: string;
  requested: Record<string, any>;
  confirmed: Record<string, any>;
  readback?: {
    exposure_us?: number;
    exposure_verified?: boolean;
    note?: string;
  };
  restart_required: boolean;
  hardware_connected: boolean;
  pending?: Record<string, any>;
  pending_restart?: Record<string, number>;
  reverts_on_restart?: string[];
}

export type SettingApplyState = 'idle' | 'pending' | 'success' | 'warning' | 'error';


export interface BackendHealthResponse {
  status: 'healthy' | 'degraded' | 'offline';
  timestamp: number;
  service: string;
  version: string;
  mode: string;
  vision_engine_connected: boolean;
  plc_connected: boolean;
  camera_connected: boolean;
}

export interface LiveTelemetryData {
  balls: BallDetection[];
  metrics: TelemetryMetrics;
  plcStatus: PLCStatus;
  /** Authoritative debounced condition (same result that drives the PLC output). */
  quorumMet: boolean;
  conditionState: ConditionState;
  invalidReason: string | null;
  /** null = no current valid inspection result (never substituted with 0). */
  qualifyingCount: number | null;
  totalCount: number | null;
  requiredCount: number;
  minDiameterMm: number | null;
  confirmFrames: number | null;
  resultAgeMs: number | null;
  cameraFrameAgeMs: number | null;
  sequenceId: number;
  timestamp: number;
  isStale: boolean;
}
