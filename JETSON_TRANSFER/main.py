#!/usr/bin/env python3
"""
Gunny Balls Real-Time Vision System — Jetson Production Launcher (main.py)

Single production startup entrypoint for NVIDIA Jetson deployment.
Coordinates startup of the Phase 11 optimized live vision pipeline:
  - Canonical model: ./final_model.pt
  - Camera: HIKROBOT GigE Vision @ 192.168.10.10
  - Exposure: 35000 us (35 ms) | Gain: 3.0 dB
  - Preprocessing: Gamma LUT (0.85) + Pan Playing-Area ROI
  - Inference: imgsz=960, conf=0.10, iou=0.68
  - Tracking: ByteTrack + 3-frame Kalman coasting
  - Visualization: GREEN boxes = YOLO detections | CYAN boxes = Kalman coasting

Does NOT install dependencies or modify model weights.
Uses absolute paths derived from its own directory.
"""

import os
import sys
import time
import signal
import logging
import argparse
import tempfile
from typing import Optional, Tuple

# 1. Determine canonical project directory (CWD independent)
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEP_DIR = os.path.join(PROJECT_DIR, "gunny_balls_jetson_deployment")

if DEP_DIR not in sys.path:
    sys.path.insert(0, DEP_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# Configure logging for journald and standard console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [GunnyBall.Main]: %(message)s"
)
logger = logging.getLogger("GunnyBall.Main")

# Exit code for a controlled restart requested from the dashboard (EX_TEMPFAIL). systemd
# (Restart=on-failure) and scripts/start_vision_gui.sh both start the process again.
RESTART_EXIT_CODE = 75


def acquire_instance_lock(lock_name: str = "gunny_balls_vision.lock") -> Tuple[Optional[object], bool]:
    """
    Ensure only one instance of the vision pipeline runs at any given time.
    Prevents dual processes from fighting for the exclusive GigE camera connection.
    Returns (lock_file_handle, is_locked).
    """
    lock_dir = "/tmp" if os.path.exists("/tmp") and os.path.isdir("/tmp") else tempfile.gettempdir()
    lock_file = os.path.join(lock_dir, lock_name)
    try:
        f = open(lock_file, "a+")
        if sys.platform != "win32":
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        f.seek(0)
        f.truncate()
        f.write(f"{os.getpid()}\n")
        f.flush()
        return f, True
    except (IOError, OSError, BlockingIOError):
        return None, False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gunny Balls Production Launcher (Jetson GigE Live Vision)"
    )
    # Production defaults verified in Phase 11 optimization
    parser.add_argument("--camera-ip", type=str, default="192.168.10.10", help="Camera GigE IP address")
    parser.add_argument("--exposure-us", type=int, default=35000, help="Camera exposure time in microseconds (default: 35000)")
    parser.add_argument("--gain-db", type=float, default=3.0, help="Camera analog gain in dB")
    parser.add_argument("--conf", type=float, default=0.10, help="YOLO confidence threshold")
    parser.add_argument("--iou", type=float, default=0.68, help="YOLO NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO input image size")
    parser.add_argument("--model", type=str, default=None, help="Path to YOLO model weights (default: final_model.pt)")
    parser.add_argument("--regions", type=str, default=None, help="Path to detection regions JSON")
    parser.add_argument("--video", type=str, default=None, help="Optional video file for offline fallback testing")
    parser.add_argument("--no-display", action="store_true", help="Force headless execution without OpenCV window")
    parser.add_argument("--max-reconnect-attempts", type=int, default=15, help="Camera connection retry limit (0 for unlimited)")
    parser.add_argument("--reconnect-delay", type=float, default=2.0, help="Seconds between connection retry attempts")
    parser.add_argument("--camera-stall-timeout", type=float, default=30.0, help="Exit for a supervisor restart when a connected camera delivers no frame for this many seconds (0 = disabled)")
    parser.add_argument("--plc-mode", type=str, choices=["disabled", "simulated", "modbus_tcp", "tcp_json"], default=None, help="PLC communication mode")
    parser.add_argument("--plc-host", "--plc-ip", dest="plc_host", type=str, default=None, help="PLC Modbus TCP host IP (default: 192.168.10.2)")
    parser.add_argument("--plc-port", type=int, default=None, help="PLC Modbus TCP port (default: 502)")
    parser.add_argument("--plc-unit-id", type=int, default=None, help="PLC Modbus unit/slave ID (default: 1)")
    parser.add_argument("--plc-register", type=int, default=None, help="PLC holding register address (default: 0)")
    parser.add_argument("--plc-value", type=int, default=None, help="PLC trigger integer value (default: 123)")
    parser.add_argument("--plc-enable-writes", action="store_true", help="Enable physical writes to PLC")
    parser.add_argument("--plc-enable-trigger", action="store_true", help="Explicitly enable 5-ball PLC trigger")
    parser.add_argument("--no-plc-trigger", action="store_true", help="Disable 5-ball PLC trigger")
    parser.add_argument("--enable-telemetry", action="store_true", default=False, help="Enable non-blocking UDP production telemetry publisher to 127.0.0.1")
    parser.add_argument("--telemetry-port", type=int, default=9099, help="Local UDP telemetry port (default: 9099)")
    parser.add_argument("--allow-multiple", action="store_true", default=False, help="Bypass single-instance lock check (for offline/test environments)")

    args = parser.parse_args()

    # Telemetry port validation
    if args.telemetry_port < 1 or args.telemetry_port > 65535:
        logger.fatal(f"Invalid telemetry port: {args.telemetry_port}. Must be between 1 and 65535.")
        return 1

    # Enforce single-instance lock to prevent dual camera contention
    lock_handle = None
    if not args.allow_multiple:
        lock_handle, is_locked = acquire_instance_lock()
        if not is_locked:
            logger.warning(
                "Another instance of Gunny Balls Vision is already active. "
                "Exiting cleanly to prevent dual camera contention."
            )
            return 0

    logger.info("=" * 65)
    logger.info("GUNNY BALLS PRODUCTION VISION SYSTEM — STARTUP")
    logger.info("=" * 65)
    logger.info(f"Project Directory  : {PROJECT_DIR}")
    logger.info(f"Deployment Package : {DEP_DIR}")

    # Canonical paths
    model_path = args.model if args.model else os.path.join(PROJECT_DIR, "final_model.pt")
    regions_path = args.regions if args.regions else os.path.join(DEP_DIR, "config", "detection_regions_live.json")

    # Static pre-flight validation
    if not os.path.isfile(model_path):
        logger.fatal(f"Production model not found at: {model_path}")
        return 1
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    logger.info(f"YOLO Model Path    : {model_path} ({model_size_mb:.2f} MB)")

    if not os.path.isfile(regions_path):
        logger.fatal(f"Detection regions configuration not found at: {regions_path}")
        return 1
    logger.info(f"Regions Config     : {regions_path}")

    logger.info(f"Camera IP Address  : {args.camera_ip}")
    logger.info(f"Exposure / Gain    : {args.exposure_us} us / {args.gain_db} dB")
    logger.info(f"Inference Config   : imgsz={args.imgsz}, conf={args.conf:.2f}, iou={args.iou:.2f}")
    if args.enable_telemetry:
        logger.info(f"Production Telemetry: ENABLED (udp://127.0.0.1:{args.telemetry_port} @ max 10 Hz)")
    else:
        logger.info("Production Telemetry: DISABLED (default)")

    # Detect display environment
    has_display = bool(os.environ.get("DISPLAY"))
    if args.no_display or not has_display:
        logger.info("Display Mode       : HEADLESS (telemetry via journald heartbeat)")
        run_headless = True
    else:
        logger.info(f"Display Mode       : GUI Window (DISPLAY={os.environ.get('DISPLAY')})")
        run_headless = False

    # Import production runner
    try:
        try:
            from gunny_balls_jetson_deployment.live_camera_app_optimized import OptimizedLiveCameraRunner
        except ImportError:
            from live_camera_app_optimized import OptimizedLiveCameraRunner  # type: ignore[import-not-found]
    except ImportError as e:
        logger.fatal(f"Failed to import production live vision runner: {e}", exc_info=True)
        return 1

    # Instantiate runner
    try:
        runner = OptimizedLiveCameraRunner(
            camera_ip=args.camera_ip,
            model_path=model_path,
            filter_config=regions_path,
            exposure_us=args.exposure_us,
            gain_db=args.gain_db,
            conf_thresh=args.conf,
            iou_thresh=args.iou,
            imgsz=args.imgsz,
            video_fallback=args.video,
            no_display=run_headless,
            max_reconnect_attempts=args.max_reconnect_attempts,
            reconnect_delay=args.reconnect_delay,
            camera_stall_timeout=args.camera_stall_timeout,
            plc_mode=args.plc_mode,
            plc_host=args.plc_host,
            plc_port=args.plc_port,
            plc_unit_id=args.plc_unit_id,
            plc_register=args.plc_register,
            plc_value=args.plc_value,
            plc_enable_writes=args.plc_enable_writes,
            plc_enable_trigger=True if args.plc_enable_trigger else (False if args.no_plc_trigger else None),
            enable_telemetry=args.enable_telemetry,
            telemetry_port=args.telemetry_port
        )
    except Exception as e:
        logger.fatal(f"Failed to initialize OptimizedLiveCameraRunner: {e}", exc_info=True)
        return 1

    # Clean signal handling
    shutdown_requested = False

    def handle_signal(sig, frame):
        nonlocal shutdown_requested
        sig_name = signal.Signals(sig).name
        if shutdown_requested:
            # Already shutting down: do not interrupt the runner's cleanup (PLC safe state, camera release)
            logger.info(f"Received signal {sig_name} ({sig}) again; shutdown already in progress.")
            return
        logger.info(f"Received signal {sig_name} ({sig}). Initiating clean shutdown...")
        shutdown_requested = True
        # Leave the live loop through its finally block (camera, inference, PLC cleanup run there).
        # Previously only a flag was set, which nothing read, so SIGINT/SIGTERM never stopped the
        # process and systemd / the GUI launcher had to SIGKILL it (no cleanup at all).
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_signal)

    # Execute production live loop
    logger.info("Starting live camera acquisition and vision pipeline...")
    try:
        success = runner.run()
        if success:
            logger.info("Production vision pipeline stopped normally.")
            return 0
        if getattr(runner, "restart_requested", False):
            logger.warning(f"Controlled restart requested; exiting with code {RESTART_EXIT_CODE} for the supervisor to restart.")
            return RESTART_EXIT_CODE
        logger.error("Production vision pipeline exited with failure (camera lost / unavailable or runtime error).")
        return 1
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received. Exiting cleanly.")
        return 0
    except Exception as e:
        logger.fatal(f"Fatal error during production execution: {e}", exc_info=True)
        return 1
    finally:
        if lock_handle:
            try:
                lock_handle.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
