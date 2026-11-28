#!/usr/bin/env python3
"""
Step C: Live Camera Optical Preprocessing Verification (WITHOUT YOLO)

Purpose:
  Applies the EXACT validated GunnyBallPreprocessor to live HIKROBOT camera frames
  and presents a side-by-side comparison (Raw vs Preprocessed).

Pipeline:
  Camera Frame (BGR)
        ↓
  LAB Color Space
        ↓
  CLAHE on L-Channel (clipLimit=2.5, tileGridSize=8x8)
        ↓
  Unsharp Masking (strength=0.80)
        ↓
  Enhanced Frame ready for YOLO

Features:
  - Uses the identical GunnyBallPreprocessor class as the video test
  - Side-by-side display: [RAW CAMERA] on left | [CLAHE + SHARPEN] on right
  - Real-time preprocessing latency (ms) and camera acquisition FPS
  - Press 's' to save comparison snapshots (snapshot_raw.jpg, snapshot_enhanced.jpg)
  - Press 'q' or ESC to quit
"""

import os
import sys
import time
import json
import argparse
import logging
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.camera.hikrobot_camera import HikrobotCamera, find_and_import_mvs_sdk
from src.camera.gentl_camera import GentlCamera, find_gentl_producer
from src.camera.mock_camera import MockVideoCamera
from src.preprocessing.preprocessing import GunnyBallPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PreprocessView")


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
    parser = argparse.ArgumentParser(description="Live Camera Preprocessing Verification (NO YOLO)")
    parser.add_argument("--camera", choices=["mvs", "gentl", "video", "opencv"], default="mvs",
                        help="Camera backend (default: 'mvs' for HIKROBOT)")
    parser.add_argument("--config", type=str, default=os.path.join(ROOT_DIR, "config", "camera_config.json"),
                        help="Path to camera_config.json")
    parser.add_argument("--source", type=str, default=None,
                        help="Camera IP/Serial override, or video path if testing offline")
    parser.add_argument("--clahe-clip", type=float, default=2.5,
                        help="CLAHE clip limit (default: 2.5)")
    parser.add_argument("--sharpen", type=float, default=0.8,
                        help="Unsharp mask sharpening strength (default: 0.8)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    backend = args.camera or cfg.get("backend", "mvs")

    logger.info("==================================================")
    logger.info("  HIKROBOT LIVE PREPROCESSING TEST (NO YOLO)      ")
    logger.info("==================================================")
    logger.info(f"Camera Backend:     {backend.upper()}")
    logger.info(f"CLAHE Settings:     clipLimit={args.clahe_clip}, tileGridSize=(8, 8)")
    logger.info(f"Sharpening:         strength={args.sharpen}")
    logger.info("==================================================\n")

    camera = None
    if backend == "mvs":
        if not find_and_import_mvs_sdk():
            logger.error("HIKROBOT MVS SDK Python bindings not found.")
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
        sys.exit(1)

    camera.start()

    # Initialize the EXACT validated preprocessor
    preprocessor = GunnyBallPreprocessor(
        clahe_clip_limit=args.clahe_clip,
        tile_grid_size=(8, 8),
        sharpen_strength=args.sharpen
    )

    window_name = "Live Optical Preprocessing (Left: RAW | Right: CLAHE+Sharpen) — Press 's' to save, 'q' to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            frame_count += 1
            now = time.time()
            cam_fps = frame_count / max(now - start_time, 0.001)

            # Apply identical preprocessing
            t_pre0 = time.time()
            enhanced = preprocessor.process(frame)
            preproc_ms = (time.time() - t_pre0) * 1000.0

            h, w = frame.shape[:2]

            # Scale for side-by-side display
            scale = 0.5
            disp_w = int(w * scale)
            disp_h = int(h * scale)

            left = cv2.resize(frame, (disp_w, disp_h))
            right = cv2.resize(enhanced, (disp_w, disp_h))

            # Header banners
            cv2.putText(left, "RAW CAMERA FEED", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(right, "ENHANCED (CLAHE 2.5 + SHARPEN 0.8)", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

            # Combine
            cv2.line(left, (disp_w - 1, 0), (disp_w - 1, disp_h), (50, 50, 50), 2)
            combined = np.hstack([left, right])

            # Bottom status bar
            bar = np.zeros((36, combined.shape[1], 3), dtype=np.uint8)
            status_text = f"Frame: {frame_count} | Camera: {cam_fps:.1f} FPS | Preprocessing: {preproc_ms:.1f} ms | Resolution: {w}x{h} | Press 's' to save snapshot, 'q' to quit"
            cv2.putText(bar, status_text, (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)
            final_view = np.vstack([combined, bar])

            cv2.imshow(window_name, final_view)
            key = cv2.waitKey(1) & 0xFF
            if key in [27, ord('q')]:
                logger.info("Exit requested by user.")
                break
            elif key == ord('s'):
                p_raw = os.path.join(ROOT_DIR, "snapshot_live_raw.jpg")
                p_enh = os.path.join(ROOT_DIR, "snapshot_live_enhanced.jpg")
                cv2.imwrite(p_raw, frame)
                cv2.imwrite(p_enh, enhanced)
                logger.info(f"Saved snapshots:\n  {p_raw}\n  {p_enh}")

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        camera.stop()
        camera.close()
        cv2.destroyAllWindows()
        logger.info("Camera closed cleanly.")


if __name__ == "__main__":
    main()
