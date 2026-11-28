/**
 * Gunny Balls Dashboard Backend API Client.
 * Connects to the FastAPI backend for health, settings, and telemetry snapshots.
 */

import {
  BACKEND_HEALTH_URL,
  BACKEND_LOGIN_URL,
  BACKEND_LOGOUT_URL,
  BACKEND_SESSION_URL,
  BACKEND_SETTINGS_URL,
  BACKEND_TELEMETRY_URL,
  BACKEND_VISION_RESTART_URL,
} from '../config';
import type {
  BackendHealthResponse,
  BackendTelemetryResponse,
  BackendInspectionSettings,
  BackendBallDetection,
  BackendPipelineMetrics,
  BackendPLCTelemetry,
  BallDetection,
  TelemetryMetrics,
  PLCStatus,
  InspectionSettings,
  LiveTelemetryData,
  SettingsUpdateResponse,
  SettingsInfo,
  ConditionState,
} from '../types';

/** Fired when the backend answers 401: the login session is missing or expired. */
export const AUTH_EXPIRED_EVENT = 'gunny-auth-expired';

function notifyIfUnauthorized(res: Response): void {
  if (res.status === 401 && typeof window !== 'undefined') {
    window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
  }
}

/**
 * Perform a GET request with standard timeout and abort signal support.
 */
async function getJson<T>(url: string, signal?: AbortSignal, timeoutMs = 3500): Promise<T> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  const combinedSignal = signal || controller.signal;

  try {
    const res = await fetch(url, {
      method: 'GET',
      headers: {
        'Accept': 'application/json',
      },
      credentials: 'include',
      signal: combinedSignal,
    });

    if (!res.ok) {
      notifyIfUnauthorized(res);
      throw new Error(`HTTP ${res.status}: ${res.statusText}`);
    }

    return (await res.json()) as T;
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Fetch health status of the backend service.
 */
export async function fetchHealth(signal?: AbortSignal): Promise<BackendHealthResponse> {
  return getJson<BackendHealthResponse>(BACKEND_HEALTH_URL, signal);
}

/**
 * Fetch a single snapshot of telemetry from the REST endpoint.
 */
export async function fetchTelemetry(signal?: AbortSignal): Promise<BackendTelemetryResponse> {
  return getJson<BackendTelemetryResponse>(BACKEND_TELEMETRY_URL, signal);
}

/**
 * Fetch baseline inspection thresholds from the REST endpoint.
 */
export async function fetchSettings(signal?: AbortSignal): Promise<BackendInspectionSettings> {
  return getJson<BackendInspectionSettings>(BACKEND_SETTINGS_URL, signal);
}

/**
 * Update inspection thresholds live on the active camera and vision pipeline.
 */
export async function patchSettings(
  settings: Partial<BackendInspectionSettings>,
  signal?: AbortSignal,
  timeoutMs = 4000
): Promise<SettingsUpdateResponse> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  const combinedSignal = signal || controller.signal;

  try {
    const res = await fetch(BACKEND_SETTINGS_URL, {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/json',
      },
      body: JSON.stringify(settings),
      credentials: 'include',
      signal: combinedSignal,
    });

    const data = await res.json().catch(() => null);

    if (!res.ok) {
      notifyIfUnauthorized(res);
      const msg = data?.message || data?.detail || `HTTP ${res.status}: ${res.statusText}`;
      throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    }

    return data as SettingsUpdateResponse;
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Ask the backend for a controlled restart of the vision process (applies pending imgsz).
 * The vision process restarts under its own supervisor; no second instance is started.
 */
export async function restartVision(timeoutMs = 4000): Promise<{ status: string; message?: string }> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(BACKEND_VISION_RESTART_URL, {
      method: 'POST',
      headers: { 'Accept': 'application/json' },
      credentials: 'include',
      signal: controller.signal,
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      notifyIfUnauthorized(res);
      throw new Error(data?.message || `HTTP ${res.status}: ${res.statusText}`);
    }
    return data;
  } finally {
    clearTimeout(timeoutId);
  }
}


// ============================================================================
// Dashboard login
// ============================================================================

export interface SessionInfo {
  authenticated: boolean;
  username: string | null;
}

/** Ask the backend whether this browser is logged in. Throws if the backend is unreachable. */
export async function fetchSession(timeoutMs = 4000): Promise<SessionInfo> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(BACKEND_SESSION_URL, {
      headers: { 'Accept': 'application/json' },
      credentials: 'include',
      cache: 'no-store',
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${res.statusText}`);
    }
    const data = await res.json();
    return { authenticated: Boolean(data?.authenticated), username: data?.username ?? null };
  } finally {
    clearTimeout(timeoutId);
  }
}

/** Log in; resolves with the session or throws with the backend's message. */
export async function login(username: string, password: string, timeoutMs = 8000): Promise<SessionInfo> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(BACKEND_LOGIN_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({ username, password }),
      signal: controller.signal,
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      throw new Error(typeof data?.detail === 'string' ? data.detail : `Login failed (HTTP ${res.status})`);
    }
    return { authenticated: true, username: data?.username ?? username };
  } catch (err) {
    if (controller.signal.aborted) {
      throw new Error('The dashboard backend did not answer. Check that the Jetson is on and reachable.');
    }
    if (err instanceof TypeError) {
      throw new Error('Cannot reach the dashboard backend.');
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

export async function logout(): Promise<void> {
  try {
    await fetch(BACKEND_LOGOUT_URL, { method: 'POST', credentials: 'include' });
  } catch {
    // Even if the backend is unreachable, the page returns to the login screen.
  }
}

// ============================================================================
// Payload mappers: snake_case backend schemas -> camelCase frontend models
// ============================================================================

export function mapBackendBall(b: BackendBallDetection): BallDetection {
  return {
    id: b.id,
    status: b.status,
    confidence: b.confidence,
    diameterMm: b.diameter_mm,
    bbox: b.bbox,
    velocity: b.velocity,
    qualifies: b.qualifies,
    x: b.x,
    y: b.y,
  };
}

export function mapBackendMetrics(m: BackendPipelineMetrics): TelemetryMetrics {
  return {
    cameraFps: m.camera_fps,
    liveFps: m.live_fps,
    aiLatencyMs: m.ai_latency_ms,
    aiFps: m.ai_fps,
    frameAgeMs: m.frame_age_ms,
    device: m.device,
    model: m.model,
    imageResolution: m.resolution,
  };
}

export function mapBackendPLC(plc: BackendPLCTelemetry): PLCStatus {
  // Confirmed value: only what the PLC acknowledged. Unknown stays null (never shown as 0).
  const ack = plc.confirmed_output ?? plc.last_acknowledged_plc_write;
  const output: 0 | 1 | null = ack === 1 ? 1 : ack === 0 ? 0 : null;
  const desiredRaw = plc.desired_output ?? (plc.computed_trigger_condition ? 1 : 0);
  const desired: 0 | 1 = desiredRaw === 1 ? 1 : 0;

  return {
    connected: plc.connected,
    host: plc.host,
    port: plc.port,
    unitId: plc.unit_id,
    registerAddress: plc.register_address,
    outputState: output,
    desiredState: desired,
    writeMode: plc.write_mode ?? null,
    inSync: plc.in_sync ?? null,
    lastWriteOk: plc.last_write_ok ?? null,
    lastWriteError: plc.last_write_error ?? null,
    lastWriteAgeSec: plc.last_write_age_sec ?? null,
    writeFailures: plc.write_failures ?? null,
    readBackStatus: plc.register_read_back_status,
    statusMessage: plc.status_message ?? null,
    duplicateSuppression: plc.duplicate_suppression_active,
    consecutiveMetFrames: plc.consecutive_met_frames,
    consecutiveRequiredFrames: plc.consecutive_required_frames,
    lastTriggerTimestamp: plc.last_trigger_timestamp,
    totalTriggersSent: plc.total_triggers_sent,
    simulationMode: plc.simulation_mode,
    computedTriggerCondition: plc.computed_trigger_condition,
    registerReadBack: plc.register_read_back,
    physicalMachineFeedback: plc.physical_machine_feedback,
  };
}

export function mapBackendSettings(s: BackendInspectionSettings): InspectionSettings {
  return {
    exposureUs: s.exposure_us,
    gainDb: s.gain_db,
    requiredBalls: s.required_balls,
    minDiameterMm: s.min_diameter_mm,
    confThreshold: s.conf_threshold,
    iouThreshold: s.iou_threshold,
    imgsz: s.imgsz ?? 512,
    maxCoastFrames: 3,
  };
}

export function mapBackendSettingsInfo(s: BackendInspectionSettings): SettingsInfo {
  return {
    runtimeMode: s.runtime_mode,
    hardwareConnected: Boolean(s.hardware_connected),
    cameraReadbackUs: s.camera_readback_us ?? null,
    cameraReadbackVerified: s.camera_readback_verified ?? null,
    pendingRestart: s.pending_restart ?? {},
    fixedByStartCommand: s.fixed_by_start_command ?? [],
  };
}

/**
 * Values the running pipeline confirmed in a PATCH response (backend keys -> frontend keys).
 * Requested-but-unconfirmed values are deliberately not included.
 */
export function mapConfirmedSettings(confirmed: Record<string, any> | undefined): Partial<InspectionSettings> {
  const c = confirmed ?? {};
  const res: Partial<InspectionSettings> = {};
  if (typeof c.exposure_us === 'number') res.exposureUs = c.exposure_us;
  if (typeof c.gain_db === 'number') res.gainDb = c.gain_db;
  if (typeof c.required_balls === 'number') res.requiredBalls = c.required_balls;
  if (typeof c.min_diameter_mm === 'number') res.minDiameterMm = c.min_diameter_mm;
  if (typeof c.conf_threshold === 'number') res.confThreshold = c.conf_threshold;
  if (typeof c.iou_threshold === 'number') res.iouThreshold = c.iou_threshold;
  if (typeof c.imgsz === 'number') res.imgsz = c.imgsz;
  return res;
}

export function mapFrontendToBackendSettings(
  s: Partial<InspectionSettings>
): Partial<BackendInspectionSettings> {
  const res: Partial<BackendInspectionSettings> = {};
  if (s.exposureUs !== undefined) res.exposure_us = s.exposureUs;
  if (s.gainDb !== undefined) res.gain_db = s.gainDb;
  if (s.requiredBalls !== undefined) res.required_balls = s.requiredBalls;
  if (s.minDiameterMm !== undefined) res.min_diameter_mm = s.minDiameterMm;
  if (s.confThreshold !== undefined) res.conf_threshold = s.confThreshold;
  if (s.iouThreshold !== undefined) res.iou_threshold = s.iouThreshold;
  if (s.imgsz !== undefined) res.imgsz = s.imgsz;
  return res;
}


export function mapTelemetryPayload(payload: BackendTelemetryResponse): LiveTelemetryData {
  const insp = payload.inspection ?? null;
  // Older publishers do not send the inspection block: their condition validity is UNKNOWN
  const conditionState: ConditionState = insp ? insp.condition_state : 'UNKNOWN';
  return {
    balls: (payload.balls || []).map(mapBackendBall),
    metrics: mapBackendMetrics(payload.metrics),
    plcStatus: mapBackendPLC(payload.plc),
    quorumMet: insp ? insp.condition_state === 'TRUE' : payload.quorum_met,
    conditionState,
    invalidReason: insp?.invalid_reason ?? null,
    qualifyingCount: payload.qualifying_balls ?? null,
    totalCount: payload.total_balls ?? null,
    requiredCount: payload.required_balls,
    minDiameterMm: insp?.min_diameter_mm ?? null,
    confirmFrames: insp?.confirm_frames ?? null,
    resultAgeMs: insp?.result_age_ms ?? null,
    cameraFrameAgeMs: insp?.camera_frame_age_ms ?? null,
    sequenceId: payload.sequence_id,
    timestamp: payload.timestamp,
    isStale: payload.is_stale,
  };
}
