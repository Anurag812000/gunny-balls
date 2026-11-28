"""
FastAPI Backend Application for Gunny Balls Jetson Inspection Dashboard.
IPC-Integrated Telemetry Service (Phase 14).
"""

from __future__ import annotations

import os
import asyncio
import logging
import time
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from . import auth
from .ipc import TelemetryState, get_ipc_consumer, get_settings_control_client
from .mock_data import MOCK_SETTINGS
from .schemas import (
    HealthResponseSchema,
    IPCDiagnosticSchema,
    InspectionSettingsSchema,
    SettingsUpdateRequest,
    SettingsUpdateResponseSchema,
    TelemetryResponseSchema,
)

# Configure application logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [GunnyBall.Backend]: %(message)s",
)
logger = logging.getLogger("GunnyBall.Backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager ensuring local IPC consumer starts and stops cleanly."""
    consumer = get_ipc_consumer()
    consumer.start()
    logger.info("IPC consumer started on backend application startup.")
    try:
        yield
    finally:
        consumer.stop()
        logger.info("IPC consumer stopped on backend application shutdown.")


app = FastAPI(
    title="Gunny Balls Vision & PLC Dashboard Backend",
    version="1.1.0",
    description="FastAPI telemetry and control interface with local IPC ingestion for NVIDIA Jetson Live Inspection System.",
    lifespan=lifespan,
)

# =============================================================================
# CORS Configuration (Restricted Narrow Origin Policy — No Wildcards)
# =============================================================================

DEFAULT_ALLOWED_ORIGINS = [
    # Local loopback access on Jetson / local development
    "http://localhost:8000",
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    # Documented Jetson camera interface (192.168.10.20) and operator stations
    "http://192.168.10.20:8000",
    "http://192.168.10.20:5173",
    "http://192.168.10.30:8000",
    "http://192.168.10.30:5173",
    # Jetson USB device mode interface (192.168.55.1)
    "http://192.168.55.1:8000",
    "http://192.168.55.1:5173",
]


def get_allowed_origins() -> list[str]:
    """
    Retrieve narrow allowed CORS origins from documented deployment defaults
    and optional environment variable override (DASHBOARD_ALLOWED_ORIGINS).
    Zero wildcards permitted.
    """
    origins = list(DEFAULT_ALLOWED_ORIGINS)
    env_origins = os.environ.get("DASHBOARD_ALLOWED_ORIGINS")
    if env_origins:
        for orig in env_origins.split(","):
            cleaned = orig.strip()
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
    return origins


# Login check for /api and /ws routes (added before CORS so CORS stays the outer layer
# and 401 answers still carry the CORS headers)
app.add_middleware(auth.AuthMiddleware)

# Configure CORS restricted strictly to documented deployment origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["*"],
)



# =============================================================================
# Login / Session Endpoints
# =============================================================================

def _client_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@app.post("/api/login", tags=["Auth"])
async def login(request: Request) -> JSONResponse:
    """Check the dashboard ID and password; on success set the session cookie."""
    client = _client_address(request)
    wait = auth.login_blocked(client)
    if wait > 0:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": f"Too many failed logins. Try again in {int(wait) + 1} s."},
        )
    try:
        body = await request.json()
    except Exception:
        body = {}
    username = str(body.get("username", "")) if isinstance(body, dict) else ""
    password = str(body.get("password", "")) if isinstance(body, dict) else ""
    try:
        ok = auth.check_credentials(username, password)
    except Exception as exc:
        logger.error(f"Login unavailable: {exc}")
        return JSONResponse(status_code=503, content={"detail": "Login is not configured on this device."})
    if not ok:
        auth.record_failure(client)
        logger.warning(f"Failed dashboard login from {client}")
        return JSONResponse(status_code=status.HTTP_401_UNAUTHORIZED, content={"detail": "Wrong ID or password."})
    auth.clear_failures(client)
    logger.info(f"Dashboard login from {client}")
    response = JSONResponse(content={"authenticated": True, "username": username.strip()})
    response.set_cookie(
        auth.COOKIE_NAME,
        auth.create_session_token(username.strip()),
        max_age=auth.session_max_age(),
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        path="/",
    )
    return response


@app.post("/api/logout", tags=["Auth"])
async def logout() -> JSONResponse:
    response = JSONResponse(content={"authenticated": False})
    response.delete_cookie(auth.COOKIE_NAME, path="/")
    return response


@app.get("/api/session", tags=["Auth"])
async def get_session(request: Request) -> JSONResponse:
    """Tell the web page whether the browser is logged in (always answers, never 401)."""
    if not auth.auth_enabled():
        return JSONResponse(content={"authenticated": True, "username": None, "auth_enabled": False})
    user = auth.verify_session_token(request.cookies.get(auth.COOKIE_NAME))
    return JSONResponse(
        content={"authenticated": user is not None, "username": user, "auth_enabled": True},
        headers={"Cache-Control": "no-store"},
    )


# =============================================================================
# REST Endpoints
# =============================================================================

@app.get("/api/health", response_model=HealthResponseSchema, tags=["Health"])
async def get_health() -> HealthResponseSchema:
    """
    Honest system and connection health check endpoint reflecting real-time
    IPC telemetry ingestion and hardware component reachability.
    """
    consumer = get_ipc_consumer()
    state, telemetry = consumer.get_telemetry()

    if state == TelemetryState.LIVE and telemetry is not None:
        # Never label recorded fallback or synthetic simulation as live GigE
        is_live_gige = (telemetry.input_source == "HIKROBOT_GIGE" and not telemetry.is_simulation)
        if is_live_gige:
            mode = "LIVE_INTEGRATED"
        elif telemetry.input_source == "SIMULATION_VIDEO_FALLBACK":
            mode = "SIMULATION_FALLBACK"
        elif telemetry.input_source == "NO_INPUT" and not telemetry.is_simulation:
            # Vision process running, live camera not connected yet / lost
            mode = "NO_CAMERA_INPUT"
        else:
            mode = "IPC_SYNTHETIC"
        health_status = "healthy"
        vision_engine_connected = True
        plc_connected = telemetry.plc.connected and not telemetry.plc.simulation_mode
        camera_connected = is_live_gige and (telemetry.metrics.camera_fps > 0.0)
        if telemetry.inspection is not None and telemetry.inspection.invalid_reason in (
            "NO_CAMERA_FRAMES", "CAMERA_FRAMES_STALE"
        ):
            camera_connected = False
    elif state == TelemetryState.DATA_STALE:
        mode = "DATA_STALE"
        health_status = "degraded"
        vision_engine_connected = False
        plc_connected = False
        camera_connected = False
    elif state == TelemetryState.VISION_OFFLINE:
        mode = "VISION_OFFLINE"
        health_status = "offline"
        vision_engine_connected = False
        plc_connected = False
        camera_connected = False
    else:  # WAITING_FOR_DATA
        mode = "WAITING_FOR_DATA"
        health_status = "degraded"
        vision_engine_connected = False
        plc_connected = False
        camera_connected = False

    return HealthResponseSchema(
        status=health_status,
        timestamp=time.time(),
        service="gunny-balls-dashboard-backend",
        version="1.1.0",
        mode=mode,
        vision_engine_connected=vision_engine_connected,
        plc_connected=plc_connected,
        camera_connected=camera_connected,
    )


@app.get("/api/telemetry", response_model=TelemetryResponseSchema, tags=["Telemetry"])
async def get_telemetry() -> TelemetryResponseSchema:
    """
    Fetch current snapshot of inspection telemetry from IPC-fed cache.
    Returns 503 if no IPC message has arrived yet.
    """
    consumer = get_ipc_consumer()
    state, telemetry = consumer.get_telemetry()

    if state == TelemetryState.WAITING_FOR_DATA or telemetry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "WAITING_FOR_DATA",
                "message": "Waiting for telemetry from vision IPC publisher. No data received yet.",
                "vision_connected": False,
            },
        )

    return telemetry


@app.get("/api/telemetry/status", response_model=IPCDiagnosticSchema, tags=["Telemetry"])
async def get_telemetry_status() -> IPCDiagnosticSchema:
    """Diagnostic endpoint reporting IPC listener metrics, packet counters, and staleness."""
    consumer = get_ipc_consumer()
    return IPCDiagnosticSchema(**consumer.get_diagnostics())


def _find_system_config_path() -> Optional[Path]:
    env_cfg = os.environ.get("GUNNY_CONFIG_PATH")
    if env_cfg and os.path.isfile(env_cfg):
        return Path(env_cfg)
    base = Path(__file__).resolve().parent.parent.parent
    cands = [
        base / "gunny_balls_jetson_deployment" / "config" / "system_config.json",
        base.parent / "gunny_balls_jetson_deployment" / "config" / "system_config.json",
    ]
    for c in cands:
        if c.is_file():
            return c
    return None


def _persist_settings_to_config(confirmed: Dict[str, Any]) -> None:
    """Safely persist confirmed runtime settings to central system_config.json."""
    import json
    cfg_path = _find_system_config_path()
    if not cfg_path or not cfg_path.is_file():
        return
    try:
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if "exposure_us" in confirmed and "camera" in data:
            data["camera"]["exposure_us"] = int(confirmed["exposure_us"])
        if "gain_db" in confirmed and "camera" in data:
            data["camera"]["gain_db"] = float(confirmed["gain_db"])
        if "conf_threshold" in confirmed and "model" in data:
            data["model"]["conf_threshold"] = float(confirmed["conf_threshold"])
        if "iou_threshold" in confirmed and "model" in data:
            data["model"]["iou_threshold"] = float(confirmed["iou_threshold"])
        if "imgsz" in confirmed and "model" in data:
            data["model"]["imgsz"] = int(confirmed["imgsz"])
        if "min_diameter_mm" in confirmed:
            val = float(confirmed["min_diameter_mm"])
            if "plc" in data:
                data["plc"]["min_diameter_mm"] = val
            if "quorum" in data:
                data["quorum"]["min_ball_diameter_mm"] = val
        if "required_balls" in confirmed:
            b_cnt = int(confirmed["required_balls"])
            if "plc" in data:
                data["plc"]["target_count"] = b_cnt
            if "quorum" in data:
                data["quorum"]["min_ball_count"] = b_cnt

        tmp_out = str(cfg_path) + ".tmp"
        with open(tmp_out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        os.replace(tmp_out, cfg_path)
        logger.info(f"Persisted confirmed settings to {cfg_path}")
    except Exception as exc:
        logger.warning(f"Could not persist settings to config: {exc}")


@app.get("/api/settings", response_model=InspectionSettingsSchema, tags=["Settings"])
async def get_settings() -> InspectionSettingsSchema:
    """
    Settings the running vision process is actually using (queried live on every call).
    When the vision process is not reachable, the last values it reported are returned with
    runtime_mode VISION_OFFLINE and hardware_connected False (not live, nothing verified).
    """
    global _LAST_FIXED_BY_START
    client = get_settings_control_client()
    live = client.get_live_settings(timeout_sec=0.5)
    if live and live.get("status") == "success" and "settings" in live:
        s = live["settings"]
        if "exposure_us" in s:
            MOCK_SETTINGS.exposure_us = int(s["exposure_us"])
        if "gain_db" in s:
            MOCK_SETTINGS.gain_db = float(s["gain_db"])
        if "conf_threshold" in s:
            MOCK_SETTINGS.conf_threshold = float(s["conf_threshold"])
        if "iou_threshold" in s:
            MOCK_SETTINGS.iou_threshold = float(s["iou_threshold"])
        if "min_diameter_mm" in s:
            MOCK_SETTINGS.min_diameter_mm = float(s["min_diameter_mm"])
        if "required_balls" in s:
            MOCK_SETTINGS.required_balls = int(s["required_balls"])
        if "imgsz" in s:
            MOCK_SETTINGS.imgsz = int(s["imgsz"])
        MOCK_SETTINGS.hardware_connected = bool(s.get("hardware_connected", False))
        readback = s.get("camera_readback_us")
        MOCK_SETTINGS.camera_readback_us = float(readback) if readback is not None else None
        MOCK_SETTINGS.camera_readback_verified = bool(s.get("exposure_verified", False))
        MOCK_SETTINGS.pending_restart = dict(s.get("pending_restart") or {})
        MOCK_SETTINGS.fixed_by_start_command = list(s.get("fixed_by_start_command") or [])
        _LAST_FIXED_BY_START = list(MOCK_SETTINGS.fixed_by_start_command)
        # Vision process answered: parameters are live (camera values only verified when connected)
        MOCK_SETTINGS.runtime_mode = "LIVE_INTEGRATED"
        return MOCK_SETTINGS

    # Vision process not reachable: last reported values, explicitly NOT live
    offline = MOCK_SETTINGS.model_copy()
    offline.hardware_connected = False
    offline.camera_readback_verified = False
    offline.runtime_mode = "VISION_OFFLINE"
    return offline


# Settings the vision start command fixes (learned from the running process; used for offline messages)
_LAST_FIXED_BY_START: list = []


@app.patch("/api/settings", response_model=SettingsUpdateResponseSchema, tags=["Settings"])
async def patch_settings(request: SettingsUpdateRequest) -> Dict[str, Any]:
    """
    Apply inspection settings to the running vision pipeline over the local control channel.
    Only values the pipeline accepted are reported as confirmed (camera values after camera readback).
    Stored-but-not-applied values are reported separately (pending / pending_restart), and nothing is
    reported as applied when the vision process is not running.
    """
    changes = request.model_dump(exclude_unset=True)
    changes.pop("operator_confirmed", None)

    if not changes:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "code": "EMPTY_UPDATE",
                "message": "No valid settings parameters provided in request.",
                "requested": {},
                "confirmed": {},
                "restart_required": False,
                "hardware_connected": False,
            },
        )

    logger.info(f"Settings mutation requested: {changes}")

    # Transmit mutation to active vision pipeline via local control channel
    client = get_settings_control_client()
    live_result = client.send_settings_update(changes, timeout_sec=1.5)

    if live_result is not None:
        confirmed = dict(live_result.get("confirmed", {}) or {})
        pending = dict(live_result.get("pending", {}) or {})
        pending_restart = dict(live_result.get("pending_restart", {}) or {})
        readback = dict(live_result.get("readback", {}) or {})
        errors = list(live_result.get("errors", []) or [])
        reverts = list(live_result.get("reverts_on_restart", []) or [])
        restart_req = bool(live_result.get("restart_required", False))
        hw_conn = bool(live_result.get("hardware_connected", False))

        # Cache only what the running pipeline actually accepted
        for k, v in confirmed.items():
            if hasattr(MOCK_SETTINGS, k):
                setattr(MOCK_SETTINGS, k, v)
        if readback.get("exposure_verified") and readback.get("exposure_us") is not None:
            MOCK_SETTINGS.camera_readback_us = float(readback["exposure_us"])
            MOCK_SETTINGS.camera_readback_verified = True
        elif "exposure_us" in changes:
            MOCK_SETTINGS.camera_readback_verified = False
        MOCK_SETTINGS.pending_restart = pending_restart
        MOCK_SETTINGS.hardware_connected = hw_conn
        MOCK_SETTINGS.runtime_mode = "LIVE_INTEGRATED"

        # Persist accepted values (confirmed, stored for the next camera connection, or for the restart)
        to_persist = {**pending, **confirmed}
        if "imgsz" in pending_restart and "imgsz" in changes:
            to_persist["imgsz"] = pending_restart["imgsz"]
        _persist_settings_to_config(to_persist)

        notes = []
        if live_result.get("message"):
            notes.append(str(live_result["message"]))
        if reverts:
            notes.append(
                "Applied live, but set again by the vision start command on restart: " + ", ".join(reverts) + "."
            )
        content = {
            "requested": changes,
            "confirmed": confirmed,
            "pending": pending,
            "pending_restart": pending_restart,
            "readback": readback,
            "restart_required": restart_req,
            "hardware_connected": hw_conn,
            "reverts_on_restart": reverts,
        }

        if errors:
            err_msg = "; ".join(str(e) for e in errors)
            logger.error(f"Live settings mutation rejected by vision pipeline: {err_msg}")
            if confirmed or pending:
                content.update({
                    "status": "partial_failure",
                    "code": "PARTIAL_HARDWARE_UPDATE",
                    "message": f"Not applied: {err_msg}. Other values: " + (" ".join(notes) or "applied."),
                })
                return JSONResponse(status_code=status.HTTP_200_OK, content=content)
            content.update({"status": "error", "code": "HARDWARE_UPDATE_FAILED", "message": err_msg})
            return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=content)

        content.update({
            "status": "applied",
            "message": " ".join(notes) or "Settings applied to the running vision pipeline.",
        })
        return JSONResponse(status_code=status.HTTP_200_OK, content=content)

    # Vision process not reachable: nothing is applied. Values are saved to system_config.json
    # (read by the vision process at its next start) and reported as pending, never as applied.
    _persist_settings_to_config(changes)
    fixed = [k for k in _LAST_FIXED_BY_START if k in changes]
    message = (
        "Vision process is not running or not reachable: settings were NOT applied. "
        "They were saved to system_config.json for the next vision start."
    )
    if fixed:
        message += " Note: " + ", ".join(fixed) + " are set by the vision start command and will not change at restart."
    logger.warning(f"Settings saved but not applied (vision pipeline offline): {changes}")
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "status": "saved_pending",
            "code": "VISION_OFFLINE",
            "message": message,
            "requested": changes,
            "confirmed": {},
            "pending": changes,
            "pending_restart": {},
            "readback": {"exposure_verified": False},
            "restart_required": False,
            "hardware_connected": False,
            "reverts_on_restart": fixed,
        },
    )


@app.post("/api/vision/restart", tags=["Settings"])
async def restart_vision() -> JSONResponse:
    """
    Controlled restart of the vision process (needed to apply a pending imgsz change).
    The process leaves its live loop with full cleanup (PLC safe state 0, camera release) and exits;
    its supervisor (main.service or the GUI launcher) starts it again, so no second instance is created.
    """
    client = get_settings_control_client()
    result = client.request_restart("dashboard: apply pending settings", timeout_sec=1.5)
    if result is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "error", "message": "Vision process not reachable on the local control channel; nothing was restarted."},
        )
    logger.warning("Controlled vision restart requested from the dashboard.")
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=result)


# =============================================================================
# Live Stream & Snapshot Endpoints (Zero Second Camera Connection)
# =============================================================================

def get_stream_frame_path() -> str:
    """Return POSIX shared memory path (/dev/shm) or temp dir for frame streaming."""
    env_path = os.environ.get("GUNNY_FRAME_PATH")
    if env_path:
        return env_path
    if os.path.exists("/dev/shm") and os.path.isdir("/dev/shm"):
        return "/dev/shm/gunny_balls_frame.jpg"
    return os.path.join(tempfile.gettempdir(), "gunny_balls_frame.jpg")


# A shared frame older than this is not streamed and is reported as STALE.
STREAM_FRAME_FRESHNESS_SEC = 3.0


def get_stream_frame_status() -> Dict[str, Any]:
    """
    Report whether the shared JPEG written by the vision process is usable by /api/stream.

    States:
      LIVE     - file exists, is non-empty, readable, and younger than STREAM_FRAME_FRESHNESS_SEC
      STALE    - file exists and is readable but has not been updated within the freshness window
      NO_FRAME - file is missing, empty, or unreadable (see "error" for the reason)
    """
    frame_path = get_stream_frame_path()
    status_body: Dict[str, Any] = {
        "state": "NO_FRAME",
        "age_sec": None,
        "size_bytes": None,
        "readable": False,
        "error": None,
        "freshness_threshold_sec": STREAM_FRAME_FRESHNESS_SEC,
        "frame_path": frame_path,
        "timestamp": time.time(),
    }

    try:
        stat = os.stat(frame_path)
    except FileNotFoundError:
        status_body["error"] = "Shared frame file does not exist (vision process not writing frames)."
        return status_body
    except OSError as exc:
        status_body["error"] = f"Cannot stat shared frame file: {type(exc).__name__}: {exc}"
        return status_body

    if not os.path.isfile(frame_path):
        status_body["error"] = "Shared frame path exists but is not a regular file."
        return status_body

    status_body["age_sec"] = round(max(0.0, time.time() - stat.st_mtime), 3)
    status_body["size_bytes"] = int(stat.st_size)

    if stat.st_size <= 0:
        status_body["error"] = "Shared frame file is empty."
        return status_body

    try:
        with open(frame_path, "rb") as f:
            f.read(2)
    except OSError as exc:
        status_body["error"] = f"Shared frame file is not readable: {type(exc).__name__}: {exc}"
        return status_body

    status_body["readable"] = True
    if status_body["age_sec"] < STREAM_FRAME_FRESHNESS_SEC:
        status_body["state"] = "LIVE"
    else:
        status_body["state"] = "STALE"
    return status_body


async def mjpeg_frame_generator():
    """
    Generator yielding multipart MJPEG chunks from the atomic shared memory frame
    written by the running vision process.
    Zero second camera connection: reuses existing annotated frames from memory.
    """
    frame_path = get_stream_frame_path()
    while True:
        try:
            if os.path.isfile(frame_path):
                stat = os.stat(frame_path)
                # Ensure frame was updated recently (< STREAM_FRAME_FRESHNESS_SEC)
                if time.time() - stat.st_mtime < STREAM_FRAME_FRESHNESS_SEC:
                    with open(frame_path, "rb") as f:
                        frame_bytes = f.read()
                    if frame_bytes:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                        )
            await asyncio.sleep(0.05)  # ~20 FPS polling
        except asyncio.CancelledError:
            break
        except Exception:
            await asyncio.sleep(0.1)


@app.get("/api/stream", tags=["Stream"])
async def stream_live_camera():
    """
    Live MJPEG camera feed streamed from shared memory (/dev/shm/gunny_balls_frame.jpg).
    Annotated with real ball-detection bounding boxes and HUD from the vision loop.
    Reuses existing camera connection with zero second connection.
    """
    return StreamingResponse(
        mjpeg_frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/api/stream/status", tags=["Stream"])
async def get_stream_status() -> JSONResponse:
    """
    Lightweight video availability check for the dashboard (independent of telemetry).
    Returns LIVE, STALE, or NO_FRAME using the same freshness threshold as /api/stream.
    """
    return JSONResponse(
        content=get_stream_frame_status(),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


def _downscale_jpeg(content: bytes, width: int, quality: int) -> Optional[bytes]:
    """
    Re-encode a JPEG at a smaller width for slow remote links (public link over a
    hotspot). Uses Pillow or OpenCV if the dashboard environment has one; returns
    None when neither is installed, and the caller then sends the original frame.
    """
    try:
        from io import BytesIO
        from PIL import Image  # type: ignore

        img = Image.open(BytesIO(content))
        if img.width <= width:
            return None
        height = max(1, round(img.height * width / img.width))
        img = img.convert("RGB").resize((width, height))
        out = BytesIO()
        img.save(out, format="JPEG", quality=quality)
        return out.getvalue()
    except ImportError:
        pass
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        img = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[1] <= width:
            return None
        height = max(1, round(img.shape[0] * width / img.shape[1]))
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return enc.tobytes() if ok else None
    except ImportError:
        return None


@app.get("/api/frame.jpg", tags=["Stream"])
async def get_live_frame(w: Optional[int] = None, q: int = 60):
    """
    Single JPEG snapshot of the latest annotated inspection frame.

    Optional w (pixels) asks for a smaller copy for remote viewers; q is its JPEG
    quality. Without w the frame is returned exactly as the vision process wrote it.
    """
    frame_path = get_stream_frame_path()
    if os.path.isfile(frame_path):
        stat = os.stat(frame_path)
        if time.time() - stat.st_mtime < 5.0:
            with open(frame_path, "rb") as f:
                content = f.read()
            scaled = "0"
            if w is not None and content:
                smaller = await run_in_threadpool(
                    _downscale_jpeg, content, min(max(w, 160), 1920), min(max(q, 30), 90)
                )
                if smaller is not None:
                    content, scaled = smaller, "1"
            return Response(
                content=content,
                media_type="image/jpeg",
                headers={
                    "Cache-Control": "no-cache, no-store, must-revalidate",
                    "X-Frame-Scaled": scaled,
                },
            )
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="No live camera frame currently available in shared memory.",
    )


# =============================================================================
# WebSocket Endpoint
# =============================================================================

@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    """
    Real-time telemetry stream pushing IPC-ingested frames at ~10 Hz.
    Does NOT emit fake fallback mock data while waiting for publisher.
    Stops cleanly when the client disconnects without leaking tasks.
    """
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    logger.info(f"WebSocket client connected from {client_host}")

    consumer = get_ipc_consumer()

    try:
        while True:
            state, telemetry = consumer.get_telemetry()

            # When waiting for data, do NOT send fake data — wait for first packet
            if state == TelemetryState.WAITING_FOR_DATA or telemetry is None:
                await asyncio.sleep(0.10)
                continue

            # Push live or stale frame from IPC cache
            await websocket.send_text(telemetry.model_dump_json())

            # Nominal stream rate: 10 Hz (every 100 ms)
            await asyncio.sleep(0.10)

    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected cleanly from {client_host}")
    except asyncio.CancelledError:
        logger.info(f"WebSocket task cancelled for {client_host}")
    except Exception as exc:
        logger.error(f"WebSocket error on client {client_host}: {exc}", exc_info=True)
    finally:
        logger.debug(f"WebSocket connection closed for {client_host}")


# =============================================================================
# Static Frontend Distribution & SPA Fallback
# =============================================================================

class SPAStaticFiles(StaticFiles):
    """
    StaticFiles handler with Single Page Application (SPA) fallback.
    Serves static assets directly; for unmatched non-API/non-asset routes,
    falls back to index.html to support client-side routing.
    """
    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except (HTTPException, StarletteHTTPException) as ex:
            req_path = scope.get("path", "")
            # Preserve standard 404 for API, WebSocket, and static asset misses
            if req_path.startswith(("/api", "/ws", "/assets")):
                raise ex
            if ex.status_code == 404:
                return await super().get_response("index.html", scope)
            raise


# Dynamically resolve frontend dist directory relative to this file
# Structure: dashboard/backend/app/main.py -> parent.parent.parent / "frontend" / "dist"
DEFAULT_FRONTEND_DIST = (Path(__file__).resolve().parent.parent.parent / "frontend" / "dist").resolve()
FRONTEND_DIST_DIR = Path(os.environ.get("FRONTEND_DIST_DIR", str(DEFAULT_FRONTEND_DIST))).resolve()

if FRONTEND_DIST_DIR.is_dir() and (FRONTEND_DIST_DIR / "index.html").is_file():
    app.mount(
        "/",
        SPAStaticFiles(directory=str(FRONTEND_DIST_DIR), html=True),
        name="frontend",
    )
    logger.info(f"Mounted static frontend distribution from: {FRONTEND_DIST_DIR}")
else:
    logger.warning(
        f"Frontend distribution directory not found at {FRONTEND_DIST_DIR}. "
        "Frontend static serving disabled; API endpoints remain operational."
    )

