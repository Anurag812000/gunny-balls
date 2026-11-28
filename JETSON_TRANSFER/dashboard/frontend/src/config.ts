/**
 * Gunny Balls Dashboard Backend Configuration.
 * Dynamically detects window.location so remote clients (e.g. http://192.168.10.20:8000)
 * connect to the Jetson host instead of their local machine localhost.
 */

const getInitialBackendUrl = (): string => {
  const envUrl = import.meta.env.VITE_BACKEND_URL as string | undefined;
  if (envUrl && envUrl.trim() !== '') {
    return envUrl;
  }
  if (typeof window !== 'undefined' && window.location) {
    const hostname = window.location.hostname || '127.0.0.1';
    const protocol = window.location.protocol || 'http:';
    // If running in development Vite server on port 5173 or 3000, target backend on port 8000
    if (window.location.port === '5173' || window.location.port === '3000') {
      return `${protocol}//${hostname}:8000`;
    }
    // When served from FastAPI on port 8000 or any reverse proxy, connect to current origin
    return window.location.origin;
  }
  return 'http://127.0.0.1:8000';
};

const rawBackendUrl = getInitialBackendUrl();

// Strip any trailing slashes
export const BACKEND_HTTP_URL = rawBackendUrl.replace(/\/+$/, '');

// Derive WebSocket endpoint from HTTP endpoint
export const BACKEND_WS_URL = (() => {
  if (BACKEND_HTTP_URL.startsWith('https://')) {
    return BACKEND_HTTP_URL.replace(/^https:\/\//, 'wss://') + '/ws/telemetry';
  }
  return BACKEND_HTTP_URL.replace(/^http:\/\//, 'ws://') + '/ws/telemetry';
})();

// REST API endpoints
export const BACKEND_HEALTH_URL = `${BACKEND_HTTP_URL}/api/health`;
export const BACKEND_SETTINGS_URL = `${BACKEND_HTTP_URL}/api/settings`;
export const BACKEND_VISION_RESTART_URL = `${BACKEND_HTTP_URL}/api/vision/restart`;
// Dashboard login (session cookie set by the backend)
export const BACKEND_LOGIN_URL = `${BACKEND_HTTP_URL}/api/login`;
export const BACKEND_LOGOUT_URL = `${BACKEND_HTTP_URL}/api/logout`;
export const BACKEND_SESSION_URL = `${BACKEND_HTTP_URL}/api/session`;
// Settings are re-read from the running pipeline at this interval (and after every apply)
export const SETTINGS_REFRESH_MS = 10000;
export const BACKEND_TELEMETRY_URL = `${BACKEND_HTTP_URL}/api/telemetry`;
export const BACKEND_STREAM_URL = `${BACKEND_HTTP_URL}/api/stream`;
export const BACKEND_STREAM_STATUS_URL = `${BACKEND_HTTP_URL}/api/stream/status`;
export const BACKEND_FRAME_URL = `${BACKEND_HTTP_URL}/api/frame.jpg`;

// Video availability polling (independent of telemetry WebSocket)
export const VIDEO_STATUS_POLL_MS = 1000;
export const VIDEO_STATUS_TIMEOUT_MS = 2500;

// Remote view: the page was opened through a public link or Tailscale rather than
// the plant network. A full-size MJPEG stream does not fit through a slow uplink, so
// remote viewers get smaller snapshots, one after another, at whatever rate the link allows.
const isLocalHost = (hostname: string): boolean => {
  if (hostname === 'localhost' || hostname === '::1' || hostname === '[::1]') return true;
  const m = /^(\d+)\.(\d+)\.\d+\.\d+$/.exec(hostname);
  if (!m) return false;
  const a = Number(m[1]);
  const b = Number(m[2]);
  return a === 127 || a === 10 || (a === 192 && b === 168) || (a === 172 && b >= 16 && b <= 31);
};
export const IS_REMOTE_VIEW =
  typeof window !== 'undefined' && !!window.location && !isLocalHost(window.location.hostname);
export const REMOTE_FRAME_URL = `${BACKEND_FRAME_URL}?w=800&q=60`;
// Pause between one snapshot arriving and asking for the next
export const REMOTE_FRAME_INTERVAL_MS = 250;
// Wait before retrying after a snapshot fails (no fresh frame, or the link dropped)
export const REMOTE_FRAME_RETRY_MS = 2000;
// A remote view counts as live while a snapshot arrived within this window
export const REMOTE_FRAME_FRESH_MS = 8000;
export const REMOTE_VIDEO_STATUS_POLL_MS = 3000;
export const REMOTE_VIDEO_STATUS_TIMEOUT_MS = 10000;

// Staleness threshold (ms) — if no WS frame arrives in this period, mark stale
export const STALE_TIMEOUT_MS = 2500;

// Reconnect interval (ms)
export const RECONNECT_DELAY_MS = 2000;
