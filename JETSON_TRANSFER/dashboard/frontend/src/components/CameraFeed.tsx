import React, { useRef, useState, useEffect } from 'react';
import { Maximize2, Minimize2, Play, Pause, Eye, RotateCcw, ScanLine, AlertTriangle, Radio } from 'lucide-react';
import type { BallDetection, TelemetryMetrics, PLCStatus, TelemetryStreamState, ConditionState } from '../types';
import {
  BACKEND_STREAM_URL,
  BACKEND_STREAM_STATUS_URL,
  VIDEO_STATUS_POLL_MS,
  VIDEO_STATUS_TIMEOUT_MS,
  IS_REMOTE_VIEW,
  REMOTE_FRAME_URL,
  REMOTE_FRAME_INTERVAL_MS,
  REMOTE_FRAME_RETRY_MS,
  REMOTE_FRAME_FRESH_MS,
  REMOTE_VIDEO_STATUS_POLL_MS,
  REMOTE_VIDEO_STATUS_TIMEOUT_MS,
} from '../config';
import { AUTH_EXPIRED_EVENT } from '../services/api';

type BackendVideoState = 'LIVE' | 'STALE' | 'NO_FRAME';
type VideoState = 'waiting' | 'live' | 'stale' | 'error';

interface VideoStreamStatus {
  state: BackendVideoState | null;
  ageSec: number | null;
  detail: string | null;
  requestFailed: boolean;
}

const INITIAL_VIDEO_STATUS: VideoStreamStatus = {
  state: null,
  ageSec: null,
  detail: null,
  requestFailed: false,
};

// Video and telemetry notices share one top-centre stack so they never overlap each other.
const NOTICE_STACK_STYLE: React.CSSProperties = {
  position: 'absolute',
  top: 10,
  left: '50%',
  transform: 'translateX(-50%)',
  zIndex: 20,
  display: 'flex',
  flexDirection: 'column',
  alignItems: 'center',
  gap: 6,
  pointerEvents: 'none',
};

const NOTICE_ITEM_STYLE: React.CSSProperties = {
  position: 'static',
  transform: 'none',
};

function parseVideoStatus(body: unknown): VideoStreamStatus {
  if (typeof body === 'object' && body !== null) {
    const record = body as Record<string, unknown>;
    const state = record.state;
    if (state === 'LIVE' || state === 'STALE' || state === 'NO_FRAME') {
      return {
        state,
        ageSec: typeof record.age_sec === 'number' ? record.age_sec : null,
        detail: typeof record.error === 'string' ? record.error : null,
        requestFailed: false,
      };
    }
  }
  return { state: null, ageSec: null, detail: 'Unexpected video status response', requestFailed: true };
}

// Polls /api/stream/status independently of telemetry. A single chained timeout
// guarantees at most one request in flight; unmount cancels the timer and aborts the request.
function useVideoStreamStatus(pollMs: number, timeoutMs: number): VideoStreamStatus {
  const [status, setStatus] = useState<VideoStreamStatus>(INITIAL_VIDEO_STATUS);

  useEffect(() => {
    let disposed = false;
    let pollTimer: number | null = null;
    let activeController: AbortController | null = null;

    const fetchStatus = async (controller: AbortController): Promise<VideoStreamStatus> => {
      const timeoutTimer = window.setTimeout(() => controller.abort(), timeoutMs);
      try {
        const response = await fetch(BACKEND_STREAM_STATUS_URL, {
          cache: 'no-store',
          credentials: 'include',
          signal: controller.signal,
        });
        if (!response.ok) {
          if (response.status === 401) {
            window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
          }
          return { ...INITIAL_VIDEO_STATUS, detail: `Video status HTTP ${response.status}`, requestFailed: true };
        }
        return parseVideoStatus(await response.json());
      } catch (err) {
        const reason = controller.signal.aborted ? 'timeout' : err instanceof Error ? err.message : 'request failed';
        return { ...INITIAL_VIDEO_STATUS, detail: `Video status request failed (${reason})`, requestFailed: true };
      } finally {
        window.clearTimeout(timeoutTimer);
      }
    };

    const poll = async () => {
      pollTimer = null;
      const controller = new AbortController();
      activeController = controller;
      const next = await fetchStatus(controller);
      if (activeController === controller) {
        activeController = null;
      }
      if (disposed) return;
      setStatus(next);
      pollTimer = window.setTimeout(() => {
        void poll();
      }, pollMs);
    };

    void poll();

    return () => {
      disposed = true;
      if (pollTimer !== null) {
        window.clearTimeout(pollTimer);
      }
      activeController?.abort();
    };
  }, [pollMs, timeoutMs]);

  return status;
}

interface CameraFeedProps {
  balls: BallDetection[];
  metrics: TelemetryMetrics | null;
  plcStatus: PLCStatus | null;
  qualifyingCount: number | null;
  requiredCount: number;
  minDiameterMm: number;
  /** Authoritative debounced condition from the vision process (drives the PLC output). */
  conditionState: ConditionState;
  invalidReason: string | null;
  isPlaying: boolean;
  streamState: TelemetryStreamState;
  onTogglePlay: () => void;
  onResetBalls?: () => void;
}

export const CameraFeed: React.FC<CameraFeedProps> = ({
  balls,
  metrics,
  plcStatus,
  qualifyingCount,
  requiredCount,
  minDiameterMm,
  conditionState,
  invalidReason,
  isPlaying,
  streamState,
  onTogglePlay,
  onResetBalls,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [showOverlays, setShowOverlays] = useState<boolean>(true);
  const [showScanlines, setShowScanlines] = useState<boolean>(true);
  const [streamError, setStreamError] = useState<boolean>(false);
  const [streamRetryKey, setStreamRetryKey] = useState<number>(0);
  const [imgHasFrame, setImgHasFrame] = useState<boolean>(false);
  const videoStatus = useVideoStreamStatus(
    IS_REMOTE_VIEW ? REMOTE_VIDEO_STATUS_POLL_MS : VIDEO_STATUS_POLL_MS,
    IS_REMOTE_VIEW ? REMOTE_VIDEO_STATUS_TIMEOUT_MS : VIDEO_STATUS_TIMEOUT_MS,
  );
  // Remote view only: snapshot sequence number, time of the last snapshot that arrived,
  // and the timer that asks for the next one.
  const [snapSeq, setSnapSeq] = useState<number>(0);
  const [lastSnapAt, setLastSnapAt] = useState<number | null>(null);
  const snapTimerRef = useRef<number | null>(null);

  const scheduleNextSnapshot = (delayMs: number) => {
    if (snapTimerRef.current !== null) window.clearTimeout(snapTimerRef.current);
    snapTimerRef.current = window.setTimeout(() => {
      snapTimerRef.current = null;
      setSnapSeq((prev) => prev + 1);
    }, delayMs);
  };

  useEffect(() => {
    return () => {
      if (snapTimerRef.current !== null) window.clearTimeout(snapTimerRef.current);
    };
  }, []);

  // Auto-retry live stream reconnection if temporarily interrupted
  useEffect(() => {
    if (streamError) {
      const timer = setTimeout(() => {
        setStreamError(false);
        setImgHasFrame(false);
        setStreamRetryKey((prev) => prev + 1);
      }, 3000);
      return () => clearTimeout(timer);
    }
  }, [streamError]);

  // Video status is derived only from the shared-frame status endpoint and the <img> stream,
  // never from telemetry, so missing telemetry cannot hide or fake the camera image.
  // In the remote view a snapshot that arrived recently is proof of live video, even
  // when the status request itself was too slow to come back over the link.
  const remoteSnapFresh =
    IS_REMOTE_VIEW && lastSnapAt !== null && Date.now() - lastSnapAt < REMOTE_FRAME_FRESH_MS;
  let videoState: VideoState;
  if (remoteSnapFresh) {
    videoState = videoStatus.state === 'STALE' ? 'stale' : 'live';
  } else if (videoStatus.requestFailed || streamError) {
    videoState = 'error';
  } else if (videoStatus.state === 'LIVE') {
    videoState = 'live';
  } else if (videoStatus.state === 'STALE') {
    videoState = 'stale';
  } else {
    videoState = 'waiting';
  }
  // A stale stream keeps showing its last decoded frame (dimmed and labelled NOT LIVE).
  const showVideo = videoState === 'live' || (videoState === 'stale' && imgHasFrame);
  const videoAgeLabel = videoStatus.ageSec !== null ? `${videoStatus.ageSec.toFixed(0)}s` : '?';

  // Handle native or fallback fullscreen
  const toggleFullscreen = () => {
    if (!containerRef.current) return;

    if (!document.fullscreenElement && !isFullscreen) {
      if (containerRef.current.requestFullscreen) {
        containerRef.current.requestFullscreen().then(() => setIsFullscreen(true)).catch(() => {
          setIsFullscreen(true);
        });
      } else {
        setIsFullscreen(true);
      }
    } else {
      if (document.exitFullscreen && document.fullscreenElement) {
        document.exitFullscreen().then(() => setIsFullscreen(false)).catch(() => {
          setIsFullscreen(false);
        });
      } else {
        setIsFullscreen(false);
      }
    }
  };

  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isFullscreen) {
        if (document.fullscreenElement && document.exitFullscreen) {
          document.exitFullscreen().catch(() => {});
        }
        setIsFullscreen(false);
      }
    };
    document.addEventListener('fullscreenchange', handleFullscreenChange);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('fullscreenchange', handleFullscreenChange);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isFullscreen]);

  const hasCondition = streamState !== 'waiting' && conditionState !== 'UNKNOWN';
  const quorumMet = hasCondition && conditionState === 'TRUE';
  const conditionInvalid = hasCondition && conditionState === 'INVALID';
  const plcAckText = plcStatus ? (plcStatus.outputState === null ? '?' : String(plcStatus.outputState)) : 'N/A';
  const plcWantText = plcStatus ? String(plcStatus.desiredState) : 'N/A';
  const plcModeTag =
    plcStatus?.writeMode && plcStatus.writeMode !== 'LIVE' ? ` [${plcStatus.writeMode}]` : plcStatus?.simulationMode ? ' [SIM]' : '';

  return (
    <div
      ref={containerRef}
      className={`camera-feed-container ${isFullscreen ? 'camera-fullscreen' : ''}`}
    >
      {/* Floating Return Control visible in Fullscreen Mode */}
      {isFullscreen && (
        <button
          type="button"
          className="camera-fullscreen-floating-exit"
          onClick={toggleFullscreen}
          title="Exit Fullscreen Mode (Esc)"
        >
          <Minimize2 size={16} />
          <span>RETURN TO DASHBOARD [ESC]</span>
        </button>
      )}

      <div className="camera-header-bar">
        <div className="camera-header-left">
          {streamState === 'waiting' && (
            <span className="live-pill pill-waiting">
              TELEMETRY: WAITING FOR DATA
            </span>
          )}
          {streamState === 'live' && (
            <span className="live-pill live-pill-connected">
              TELEMETRY: LIVE ({metrics?.cameraFps ? `${metrics.cameraFps.toFixed(0)} FPS` : '10 Hz'})
            </span>
          )}
          {streamState === 'stale' && (
            <span className="live-pill live-pill-stale">
              TELEMETRY: STALE (&gt;2.5s) [NOT LIVE]
            </span>
          )}
          {streamState === 'disconnected' && (
            <span className="live-pill live-pill-disconnected">
              TELEMETRY: NO DATA, BACKEND OFFLINE
            </span>
          )}

          {/* Video status is independent of telemetry (from /api/stream/status and the <img> stream) */}
          {videoState === 'waiting' && (
            <span className="live-pill pill-waiting" title={videoStatus.detail ?? undefined}>
              VIDEO: WAITING FOR VIDEO
            </span>
          )}
          {videoState === 'live' && (
            <span
              className="live-pill live-pill-connected"
              title={IS_REMOTE_VIEW ? 'Remote view: smaller snapshots so video fits through a slow link' : undefined}
            >
              {IS_REMOTE_VIEW ? 'VIDEO: LIVE (REMOTE, REDUCED)' : 'VIDEO: LIVE'}
            </span>
          )}
          {videoState === 'stale' && (
            <span className="live-pill live-pill-stale">
              VIDEO: STALE ({videoAgeLabel}) [NOT LIVE]
            </span>
          )}
          {videoState === 'error' && (
            <span className="live-pill live-pill-disconnected" title={videoStatus.detail ?? undefined}>
              VIDEO: STREAM ERROR
            </span>
          )}
          <span className="camera-spec font-mono">HIKROBOT GigE 192.168.10.10</span>
        </div>

        <div className="camera-header-controls">
          <button
            type="button"
            className="cam-btn"
            onClick={onTogglePlay}
            title={isPlaying ? 'Pause Feed' : 'Resume Live Feed'}
            disabled={streamState === 'waiting'}
          >
            {isPlaying ? <Pause size={14} /> : <Play size={14} />}
            <span>{isPlaying ? 'PAUSE' : 'RESUME'}</span>
          </button>

          {onResetBalls && (
            <button
              type="button"
              className="cam-btn"
              onClick={onResetBalls}
              title="Clear / Reset Display Buffers"
            >
              <RotateCcw size={14} />
            </button>
          )}

          <button
            type="button"
            className={`cam-btn ${showOverlays ? 'active' : ''}`}
            onClick={() => setShowOverlays(!showOverlays)}
            title="Toggle ROI Overlays"
          >
            <Eye size={14} />
          </button>

          <button
            type="button"
            className={`cam-btn ${showScanlines ? 'active' : ''}`}
            onClick={() => setShowScanlines(!showScanlines)}
            title="Toggle Industrial Grid"
          >
            <ScanLine size={14} />
          </button>

          <button
            type="button"
            className="cam-btn cam-btn-fullscreen"
            onClick={toggleFullscreen}
            title={isFullscreen ? 'Exit Fullscreen' : 'View Fullscreen Feed'}
          >
            {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            <span>{isFullscreen ? 'EXIT' : 'EXPAND'}</span>
          </button>
        </div>
      </div>

      <div className="viewport-wrapper">
        {showScanlines && <div className="scanline-overlay"></div>}

        {/* Stacked status notices: video status first, then telemetry status */}
        <div style={NOTICE_STACK_STYLE}>
          {videoState === 'waiting' && (
            <div className="camera-stream-notice notice-stale" style={NOTICE_ITEM_STYLE}>
              <AlertTriangle size={14} />
              <span>
                VIDEO: WAITING FOR CAMERA FRAMES
                {videoStatus.detail ? `: ${videoStatus.detail}` : ''}
              </span>
            </div>
          )}
          {videoState === 'stale' && (
            <div className="camera-stream-notice notice-stale" style={NOTICE_ITEM_STYLE}>
              <AlertTriangle size={14} />
              <span>VIDEO STALE: last camera frame is {videoAgeLabel} old [NOT LIVE]</span>
            </div>
          )}
          {videoState === 'error' && (
            <div className="camera-stream-notice notice-offline" style={NOTICE_ITEM_STYLE}>
              <AlertTriangle size={14} />
              <span>
                {streamError
                  ? 'VIDEO STREAM ERROR: /api/stream connection failed, retrying in 3 s'
                  : `VIDEO STREAM ERROR: ${videoStatus.detail ?? 'video status unavailable'}`}
              </span>
            </div>
          )}
          {streamState === 'stale' && (
            <div className="camera-stream-notice notice-stale" style={NOTICE_ITEM_STYLE}>
              <AlertTriangle size={14} />
              <span>
                {isPlaying
                  ? 'TELEMETRY STALE: No updates for >2.5s [LAST RECEIVED, NOT LIVE]'
                  : 'TELEMETRY PAUSED BY OPERATOR: frozen snapshot [NOT LIVE], video stays live'}
              </span>
            </div>
          )}
          {streamState === 'disconnected' && (
            <div className="camera-stream-notice notice-offline" style={NOTICE_ITEM_STYLE}>
              <AlertTriangle size={14} />
              <span>
                {balls.length > 0
                  ? 'BACKEND OFFLINE: Telemetry frozen [LAST RECEIVED, NOT LIVE]'
                  : 'BACKEND OFFLINE: Telemetry unavailable'}
              </span>
            </div>
          )}
          {streamState === 'waiting' && showVideo && (
            <div className="camera-stream-notice notice-stale" style={NOTICE_ITEM_STYLE}>
              <AlertTriangle size={14} />
              <span>TELEMETRY: WAITING. Camera video shown without detection data</span>
            </div>
          )}
        </div>

        {/* Standby screen when waiting for initial telemetry and no camera video is available */}
        {streamState === 'waiting' && !showVideo && (
          <div className="camera-standby-overlay">
            <div className="standby-reticle">
              <Radio size={36} className="text-amber animate-pulse" />
              <div className="standby-reticle-ring"></div>
            </div>
            <div className="standby-text">
              <span className="standby-title font-mono">WAITING FOR TELEMETRY STREAM</span>
              <span className="standby-desc font-mono">
                Awaiting first valid packet from backend on /ws/telemetry. No fallback values are shown as live.
              </span>
            </div>
          </div>
        )}

        {/* Real Live Camera Feed Stream from Jetson Vision Loop (Annotated with Bounding Boxes).
            Always mounted so the MJPEG stream is requested regardless of telemetry state;
            hidden (still connected) until the status endpoint reports real frames. */}
        <img
          key={IS_REMOTE_VIEW ? 'remote' : streamRetryKey}
          src={
            IS_REMOTE_VIEW
              ? `${REMOTE_FRAME_URL}&t=${snapSeq}`
              : streamError
                ? undefined
                : `${BACKEND_STREAM_URL}?k=${streamRetryKey}`
          }
          alt="Live Camera Feed with Ball Bounding Boxes"
          className="camera-live-feed-img"
          onError={() => {
            if (IS_REMOTE_VIEW) {
              // Keep the last snapshot on screen and try again shortly.
              scheduleNextSnapshot(REMOTE_FRAME_RETRY_MS);
              return;
            }
            setImgHasFrame(false);
            setStreamError(true);
          }}
          onLoad={() => {
            setImgHasFrame(true);
            setStreamError(false);
            if (IS_REMOTE_VIEW) {
              setLastSnapAt(Date.now());
              scheduleNextSnapshot(REMOTE_FRAME_INTERVAL_MS);
            }
          }}
          style={{
            display: showVideo ? 'block' : 'none',
            filter: videoState === 'live' ? undefined : 'grayscale(1) brightness(0.45)',
          }}
        />

        {/* Schematic fallback drawn from telemetry whenever no real camera frame is being shown */}
        {!showVideo && (
        <svg
          viewBox="0 0 600 500"
          className="camera-svg-canvas"
          preserveAspectRatio="xMidYMid meet"
        >
          <defs>
            <radialGradient id="panBg" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="#131920" />
              <stop offset="70%" stopColor="#0b0f14" />
              <stop offset="100%" stopColor="#05070a" />
            </radialGradient>

            <radialGradient id="ballShade" cx="35%" cy="35%" r="65%">
              <stop offset="0%" stopColor="#4a5568" />
              <stop offset="60%" stopColor="#2d3748" />
              <stop offset="100%" stopColor="#1a202c" />
            </radialGradient>

            <pattern id="stripeExclusion" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="10" stroke="#ff3344" strokeWidth="2" opacity="0.35" />
            </pattern>
          </defs>

          {/* Machine Background */}
          <rect x="0" y="0" width="600" height="500" fill="#07090c" />

          {/* Grid lines */}
          {showScanlines && (
            <g stroke="#1a2430" strokeWidth="0.5" opacity="0.4">
              <line x1="100" y1="0" x2="100" y2="500" />
              <line x1="200" y1="0" x2="200" y2="500" />
              <line x1="300" y1="0" x2="300" y2="500" />
              <line x1="400" y1="0" x2="400" y2="500" />
              <line x1="500" y1="0" x2="500" y2="500" />
              <line x1="0" y1="100" x2="600" y2="100" />
              <line x1="0" y1="200" x2="600" y2="200" />
              <line x1="0" y1="300" x2="600" y2="300" />
              <line x1="0" y1="400" x2="600" y2="400" />
            </g>
          )}

          {/* Circular Pelletizer Pan Surface */}
          <circle
            cx="300"
            cy="270"
            r="205"
            fill="url(#panBg)"
            stroke="#202b38"
            strokeWidth="3"
          />

          {/* Pan Inner Rotation Rings */}
          <circle cx="300" cy="270" r="160" fill="none" stroke="#16202c" strokeWidth="1" strokeDasharray="6 6" />
          <circle cx="300" cy="270" r="110" fill="none" stroke="#16202c" strokeWidth="1" strokeDasharray="4 4" />
          <circle cx="300" cy="270" r="50" fill="none" stroke="#16202c" strokeWidth="1" />

          {/* Pan Playing-Area ROI Circle Overlay */}
          {showOverlays && (
            <g>
              <circle
                cx="300"
                cy="270"
                r="195"
                fill="none"
                stroke="#00ff66"
                strokeWidth="1.2"
                strokeDasharray="8 4"
                opacity="0.45"
              />
              <text x="300" y="68" fill="#00ff66" fontSize="10" textAnchor="middle" opacity="0.6" fontFamily="monospace">
                PELLETIZER PAN ROI, R=205px (~130mm)
              </text>
            </g>
          )}

          {/* Central Hub */}
          <circle cx="300" cy="270" r="18" fill="#1b2430" stroke="#334155" strokeWidth="2" />
          <circle cx="300" cy="270" r="6" fill="#0f172a" />

          {/* Render Balls only when data is available (never render mock balls while waiting) */}
          {streamState !== 'waiting' && balls.map((ball) => {
            // Qualification as decided by the vision process (strictly > min diameter)
            const isQualifying = ball.qualifies;
            const isCoasting = ball.status === 'coasting';
            const radiusPx = (ball.diameterMm * 1.54) / 2;
            const boxWidth = ball.bbox[2] - ball.bbox[0];
            const boxHeight = ball.bbox[3] - ball.bbox[1];

            // Color coding: Neon Green for Matched, Cyan for Coasting, Amber for Undersized
            const boxColor = !isQualifying ? '#ffb700' : isCoasting ? '#00e5ff' : '#00ff66';

            return (
              <g key={ball.id} className="ball-group">
                {/* Physical Ball Circle */}
                <circle
                  cx={ball.x}
                  cy={ball.y}
                  r={radiusPx}
                  fill="url(#ballShade)"
                  stroke={boxColor}
                  strokeWidth="1.8"
                />

                {/* Highlight glint */}
                <circle
                  cx={ball.x - radiusPx * 0.35}
                  cy={ball.y - radiusPx * 0.35}
                  r={radiusPx * 0.25}
                  fill="#ffffff"
                  opacity="0.3"
                />

                {/* YOLO Bounding Box */}
                <rect
                  x={ball.bbox[0]}
                  y={ball.bbox[1]}
                  width={boxWidth}
                  height={boxHeight}
                  fill="none"
                  stroke={boxColor}
                  strokeWidth="1.5"
                  strokeDasharray={isCoasting ? '4 2' : 'none'}
                />

                {/* Corner reticles */}
                <path
                  d={`M ${ball.bbox[0]} ${ball.bbox[1] + 6} L ${ball.bbox[0]} ${ball.bbox[1]} L ${ball.bbox[0] + 6} ${ball.bbox[1]}`}
                  fill="none"
                  stroke={boxColor}
                  strokeWidth="2.5"
                />
                <path
                  d={`M ${ball.bbox[2] - 6} ${ball.bbox[1]} L ${ball.bbox[2]} ${ball.bbox[1]} L ${ball.bbox[2]} ${ball.bbox[1] + 6}`}
                  fill="none"
                  stroke={boxColor}
                  strokeWidth="2.5"
                />
                <path
                  d={`M ${ball.bbox[0]} ${ball.bbox[3] - 6} L ${ball.bbox[0]} ${ball.bbox[3]} L ${ball.bbox[0] + 6} ${ball.bbox[3]}`}
                  fill="none"
                  stroke={boxColor}
                  strokeWidth="2.5"
                />
                <path
                  d={`M ${ball.bbox[2] - 6} ${ball.bbox[3]} L ${ball.bbox[2]} ${ball.bbox[3]} L ${ball.bbox[2]} ${ball.bbox[3] - 6}`}
                  fill="none"
                  stroke={boxColor}
                  strokeWidth="2.5"
                />

                {/* Velocity Vector */}
                <line
                  x1={ball.x}
                  y1={ball.y}
                  x2={ball.x + ball.velocity[0] * 12}
                  y2={ball.y + ball.velocity[1] * 12}
                  stroke={boxColor}
                  strokeWidth="1.5"
                  opacity="0.75"
                />

                {/* Label Tag Header */}
                <rect
                  x={ball.bbox[0]}
                  y={Math.max(12, ball.bbox[1] - 17)}
                  width={Math.max(90, boxWidth)}
                  height="16"
                  fill="#0c1117"
                  stroke={boxColor}
                  strokeWidth="1"
                  opacity="0.9"
                  rx="2"
                />

                <text
                  x={ball.bbox[0] + 4}
                  y={Math.max(24, ball.bbox[1] - 5)}
                  fill={boxColor}
                  fontSize="9.5"
                  fontWeight="bold"
                  fontFamily="monospace"
                >
                  #{ball.id} {isCoasting ? 'COAST' : 'BALL'} {ball.confidence.toFixed(2)} {ball.diameterMm.toFixed(0)}mm
                  {streamState !== 'live' && ' [FROZEN]'}
                </text>
              </g>
            );
          })}

          {/* Mandatory label: this canvas is never a camera image */}
          <g>
            <rect x="110" y="466" width="380" height="24" rx="3" fill="#1a0f00" stroke="#ffb700" strokeWidth="1.2" opacity="0.95" />
            <text x="300" y="483" fill="#ffb700" fontSize="12" fontWeight="bold" textAnchor="middle" fontFamily="monospace">
              SCHEMATIC FROM TELEMETRY, NO VIDEO
            </text>
          </g>
        </svg>
        )}

        {/* Real-time HUD Telemetry Overlays matching OpenCV Window */}
        <div className="camera-hud-top">
          {/* Top Line: Rates and PLC status */}
          <div className="hud-line">
            {streamState === 'waiting' || !metrics ? (
              <>
                <span className="hud-badge text-gray font-bold">LIVE FPS: N/A</span>
                <span className="hud-divider">|</span>
                <span className="text-gray">CAMERA FPS: N/A</span>
                <span className="hud-divider">|</span>
                <span className="text-gray">PLC: UNAVAILABLE</span>
                <span className="hud-divider">|</span>
                <span className="text-gray">DEV: NVIDIA Orin Nano</span>
              </>
            ) : streamState === 'live' ? (
              <>
                <span className="hud-badge text-neon font-bold">
                  LIVE: {metrics.liveFps.toFixed(1)} FPS
                </span>
                <span className="hud-divider">|</span>
                <span>CAMERA: {metrics.cameraFps.toFixed(1)} FPS</span>
                <span className="hud-divider">|</span>
                <span className={plcStatus?.outputState === 1 ? 'text-neon' : 'text-gray'}>
                  PLC: WANT {plcWantText} / ACK {plcAckText}
                  {plcModeTag}
                </span>
                <span className="hud-divider">|</span>
                <span>DEV: {metrics.device}</span>
              </>
            ) : (
              <>
                <span className="hud-badge text-amber font-bold">
                  LIVE: [NOT LIVE]
                </span>
                <span className="hud-divider">|</span>
                <span className="text-gray">CAMERA FPS: N/A</span>
                <span className="hud-divider">|</span>
                <span className="text-amber">
                  PLC: {plcStatus ? `WANT ${plcWantText} / ACK ${plcAckText} [NOT LIVE]` : 'UNAVAILABLE'}
                </span>
                <span className="hud-divider">|</span>
                <span>DEV: {metrics.device}</span>
              </>
            )}
          </div>

          {/* Middle Line: Detection Quorum and Latency */}
          <div className="hud-line hud-line-large">
            {streamState === 'waiting' || !hasCondition ? (
              <>
                <span className="text-gray font-bold font-mono">
                  COUNT: N/A [CONDITION: UNAVAILABLE]
                </span>
                <span className="hud-divider">|</span>
                <span className="text-gray font-mono">AI LATENCY: N/A</span>
              </>
            ) : conditionInvalid ? (
              <>
                <span className="text-red font-bold font-mono">
                  CONDITION: INVALID ({invalidReason ?? 'NO CURRENT INSPECTION'})
                  {qualifyingCount !== null ? `, COUNT ${qualifyingCount}/${requiredCount} [NOT USED]` : ''}
                </span>
                <span className="hud-divider">|</span>
                <span className="text-amber font-mono">PLC REQUESTED 0</span>
              </>
            ) : streamState === 'live' ? (
              <>
                <span className={quorumMet ? 'text-neon font-bold' : 'text-amber font-bold'}>
                  COUNT: {balls.length} (&gt;{minDiameterMm.toFixed(0)}mm: {qualifyingCount ?? 'N/A'}/{requiredCount})
                  {quorumMet ? ' [CONDITION TRUE]' : ' [CONDITION FALSE]'}
                </span>
                <span className="hud-divider">|</span>
                <span>AI LATENCY: {metrics?.aiLatencyMs.toFixed(1) ?? 'N/A'} ms ({metrics?.aiFps.toFixed(1) ?? 'N/A'} FPS)</span>
              </>
            ) : (
              <>
                <span className="text-amber font-bold font-mono">
                  COUNT: {balls.length} [LAST RECEIVED, NOT LIVE]
                </span>
                <span className="hud-divider">|</span>
                <span className="text-amber font-mono">AI LATENCY: [NOT LIVE]</span>
              </>
            )}
          </div>

          {/* Bottom Line: Metadata */}
          <div className="hud-line hud-line-subtle font-mono">
            {streamState === 'waiting' ? (
              <>
                <span>Frame Age: N/A</span>
                <span className="hud-divider">|</span>
                <span>Model: YOLOv11s (final_model.pt @ 640px)</span>
                <span className="hud-divider">|</span>
                <span className="text-amber">STATUS: WAITING FOR TELEMETRY STREAM</span>
              </>
            ) : (
              <>
                <span>Frame Age: {metrics?.frameAgeMs.toFixed(1) ?? 'N/A'} ms</span>
                <span className="hud-divider">|</span>
                <span>Model: {metrics?.model ?? 'YOLOv11s'} (conf=0.10, iou=0.68)</span>
                <span className="hud-divider">|</span>
                <span className="text-cyan">GREEN: YOLO Detections | CYAN: Kalman Coasting</span>
              </>
            )}
          </div>
        </div>

        {/* Legend strip on bottom right */}
        <div className="camera-legend-box">
          <div className="legend-item">
            <span className="legend-swatch swatch-green"></span>
            <span>Matched (&gt;{minDiameterMm}mm)</span>
          </div>
          <div className="legend-item">
            <span className="legend-swatch swatch-cyan"></span>
            <span>Kalman Coasting</span>
          </div>
          <div className="legend-item">
            <span className="legend-swatch swatch-amber"></span>
            <span>Undersized (&lt;{minDiameterMm}mm)</span>
          </div>
          <div className="legend-item">
            <span className="legend-swatch swatch-red"></span>
            <span>Exclusion Zone</span>
          </div>
        </div>
      </div>
    </div>
  );
};
