#!/usr/bin/env python3
"""
Step B: Live Raw Camera Feed Verification (WITHOUT YOLO)

Purpose:
  Verify HIKROBOT MV-CS050-10GC GigE Vision acquisition independently before running AI.
  Separates hardware/network camera problems from AI/detection problems.

Features:
  - Connects to HIKROBOT camera via native MVS SDK (or GenTL)
  - Displays pristine raw live camera stream
  - Telemetry: Resolution, Acquisition FPS, Latency, Frame Counter
  - Press 's' to save a snapshot (raw_camera_snapshot.jpg)
  - Press 'q' or ESC to exit cleanly
"""

import os
import sys
import time
import json
import argparse
import logging
import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.camera.hikrobot_camera import HikrobotCamera, find_and_import_mvs_sdk
from src.camera.gentl_camera import GentlCamera, find_gentl_producer
from src.camera.mock_camera import MockVideoCamera

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RawCameraView")


def load_config(config_path: str) -> dict:
    default_cfg = {
        "backend": "mvs",
        "serial_number": "",
        "camera_ip": "",
        "timeout_ms": 1000,
        "exposure_us": 35000,
        "gain": 0
    }
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                default_cfg.update(json.load(f))
        except Exception as e:
            logger.warning(f"Error reading {config_path}: {e}")
    return default_cfg


def main():
    parser = argparse.ArgumentParser(description="Live Raw Camera Feed Verification (WITHOUT YOLO)")
    parser.add_argument("--camera", choices=["mvs", "gentl", "video", "opencv"], default="mvs",
                        help="Camera backend (default: 'mvs' for HIKROBOT)")
    parser.add_argument("--config", type=str, default=os.path.join(ROOT_DIR, "config", "camera_config.json"),
                        help="Path to camera_config.json")
    parser.add_argument("--source", type=str, default=None,
                        help="Camera IP/Serial override, or video path if testing offline")
    parser.add_argument("--snapshot", type=str, default="raw_camera_snapshot.jpg",
                        help="Filename for saved snapshot")
    args = parser.parse_args()

    cfg = load_config(args.config)
    backend = args.camera or cfg.get("backend", "mvs")

    logger.info("==================================================")
    logger.info("  HIKROBOT RAW CAMERA ACQUISITION TEST (NO YOLO)  ")
    logger.info("==================================================")
    logger.info(f"Camera Backend: {backend.upper()}")
    logger.info(f"Config File:    {args.config}")
    logger.info("==================================================\n")

    camera = None
    if backend == "mvs":
        if not find_and_import_mvs_sdk():
            logger.error("HIKROBOT MVS SDK Python bindings not found. Please verify MVS installation.")
            sys.exit(1)
        camera = HikrobotCamera(
            config=cfg,
            camera_ip=args.source or cfg.get("camera_ip", ""),
            serial_number=cfg.get("serial_number", "")
        )
    elif backend == "gentl":
        cti_target = cfg.get("cti_path") or find_gentl_producer()
        camera = GentlCamera(config=cfg, cti_path=cti_target)
    elif backend == "video":
        src = args.source or os.path.join(ROOT_DIR, "..", "gunny_balls_video_test", "input", "live_demo_video.mp4")
        camera = MockVideoCamera(source=src)
    elif backend == "opencv":
        src = int(args.source) if args.source and args.source.isdigit() else 0
        camera = MockVideoCamera(source=src)

    if camera is None or not camera.open():
        logger.error(f"Failed to open camera backend '{backend}'.")
        logger.error("Please verify that the Ethernet cable is securely connected and the camera is powered on.")
        sys.exit(1)

    camera.start()
    window_name = "HIKROBOT MV-CS050-10GC — Raw Live Stream (Press 's' to snapshot, 'q' to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_count = 0
    start_time = time.time()
    t_last = time.time()

    try:
        while True:
            t0 = time.time()
            ret, frame = camera.read()
            dt_ms = (time.time() - t0) * 1000.0

            if not ret or frame is None:
                time.sleep(0.005)
                continue

            frame_count += 1
            now = time.time()
            fps = frame_count / max(now - start_time, 0.001)

            h, w = frame.shape[:2]
            disp = frame.copy()

            # Clean HUD overlay
            hud_w = 460
            hud_h = 58
            overlay = disp.copy()
            cv2.rectangle(overlay, (12, 12), (12 + hud_w, 12 + hud_h), (18, 18, 18), -1)
            cv2.addWeighted(overlay, 0.78, disp, 0.22, 0, disp)
            cv2.rectangle(disp, (12, 12), (12 + hud_w, 12 + hud_h), (60, 60, 60), 1)

            cv2.putText(disp, "HIKROBOT MV-CS050-10GC — RAW STREAM", (22, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 1, cv2.LINE_AA)
            line = f"Frame: {frame_count} | Camera FPS: {fps:.1f} | Res: {w}x{h} | Latency: {dt_ms:.1f}ms"
            cv2.putText(disp, line, (22, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)

            cv2.imshow(window_name, disp)
            key = cv2.waitKey(1) & 0xFF
            if key in [27, ord('q')]:
                logger.info("Exit requested by user.")
                break
            elif key == ord('s'):
                save_path = os.path.join(ROOT_DIR, args.snapshot)
                cv2.imwrite(save_path, frame)
                logger.info(f"Snapshot saved: {save_path} ({w}x{h})")

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        camera.stop()
        camera.close()
        cv2.destroyAllWindows()
        logger.info("Camera closed cleanly.")


if __name__ == "__main__":
    main()
