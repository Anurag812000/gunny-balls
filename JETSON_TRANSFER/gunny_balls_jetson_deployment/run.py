#!/usr/bin/env python3
"""
Production Entrypoint for Gunny Balls Vision System.
Deployable on Windows Laptop and NVIDIA Jetson Nano.

Usage:
  # Test with recorded video on laptop:
  python run.py --camera video --source test_video.mp4

  # Run with HIKROBOT camera via native MVS SDK:
  python run.py --camera mvs

  # Run with HIKROBOT camera via vendor-independent GenICam / GenTL:
  python run.py --camera gentl
"""

import os
import sys
import json
import logging
import argparse
import torch

# Ensure package root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from src.inference.ball_detector import BallDetector
from src.calibration.camera_calibration import CameraCalibrator
from src.camera.camera_interface import CameraBackend
from src.camera.gentl_camera import GentlCamera, find_gentl_producer
from src.camera.hikrobot_camera import HikrobotCamera, find_and_import_mvs_sdk
from src.camera.mock_camera import MockVideoCamera
from src.processing.jetson_live import JetsonLiveDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GannyBall.Main")


def load_config(config_path: str) -> dict:
    default_cfg = {
        "backend": "mvs",
        "serial_number": "",
        "camera_ip": "192.168.10.10",
        "cti_path": "",
        "timeout_ms": 1000,
        "exposure_us": 35000,
        "gain": 4.0,
        "packet_size": 1500,
        "jumbo_frames": False,
        "reconnect": True,
        "display": True,
    }
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                loaded = json.load(f)
                default_cfg.update(loaded)
        except Exception as e:
            logger.warning(f"Error reading {config_path}: {e}")
    return default_cfg


def main():
    parser = argparse.ArgumentParser(description="Gunny Balls Vision Inspection Pipeline")
    parser.add_argument("--camera", choices=["gentl", "mvs", "video", "opencv"], default=None,
                        help="Camera backend: 'mvs' (HIKROBOT SDK), 'gentl' (GenICam), 'video' (offline), 'opencv' (webcam)")
    parser.add_argument("--source", type=str, default=None,
                        help="Video file path (for 'video' backend) or camera serial/IP")
    parser.add_argument("--cti", type=str, default=None,
                        help="Path to GenTL Producer .cti file (for 'gentl' backend)")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to camera_config.json (defaults to live or baseline config)")
    parser.add_argument("--regions", type=str, default=None,
                        help="Path to detection_regions.json (defaults to detection_regions_live.json for live camera)")
    parser.add_argument("--model", type=str, default=os.path.join(SCRIPT_DIR, "models", "deployment_model", "best.pt"),
                        help="Path to YOLO weights (.pt or .engine)")
    parser.add_argument("--calibration", type=str, default=os.path.join(SCRIPT_DIR, "calibration", "calibration.json"),
                        help="Path to calibration.json")
    parser.add_argument("--conf", type=float, default=0.30,
                        help="YOLO detection confidence threshold (default 0.30)")
    parser.add_argument("--iou", type=float, default=0.30,
                        help="YOLO NMS IoU threshold (default 0.30)")
    parser.add_argument("--min-mm", type=float, default=25.0,
                        help="Minimum ball diameter in mm (default 25.0 mm)")
    parser.add_argument("--min-count", type=int, default=5,
                        help="Minimum detected balls quorum (default 5)")
    parser.add_argument("--confirm-frames", type=int, default=3,
                        help="Consecutive frames required for confirmation (default 3)")
    parser.add_argument("--no-tracking", action="store_true",
                        help="Disable ByteTrack multi-object tracking (detection only)")
    parser.add_argument("--tracker-config", type=str, default=os.path.join(SCRIPT_DIR, "config", "tracker_config.yaml"),
                        help="Path to tracker_config.yaml")
    parser.add_argument("--no-trails", action="store_true",
                        help="Disable trajectory trail display behind tracked balls")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable live visualization window")
    parser.add_argument("--live-plc", action="store_true",
                        help="Enable real physical PLC trigger (default is DRY_RUN simulation)")
    parser.add_argument("--exposure-us", type=int, default=None,
                        help="Camera exposure time in microseconds (default: 35000 from config)")

    args = parser.parse_args()

    # Determine camera config and backend
    requested_backend = args.camera
    cfg_path = args.config
    if cfg_path is None:
        if requested_backend in ["mvs", "gentl"]:
            cand_live_cfg = os.path.join(SCRIPT_DIR, "config", "camera_config_live.json")
            cfg_path = cand_live_cfg if os.path.exists(cand_live_cfg) else os.path.join(SCRIPT_DIR, "config", "camera_config.json")
        else:
            cfg_path = os.path.join(SCRIPT_DIR, "config", "camera_config.json")

    cam_cfg = load_config(cfg_path)
    if args.exposure_us is not None:
        cam_cfg["exposure_us"] = args.exposure_us
    backend = requested_backend or cam_cfg.get("backend", "mvs")
    display_output = not args.no_display
    dry_run_plc = not args.live_plc
    enable_tracking = not args.no_tracking

    # Determine region filter config (live 2448x2048 vs reference 1916x1024)
    if args.regions:
        regions_cfg = args.regions
    elif backend in ["mvs", "gentl"]:
        cand_live_reg = os.path.join(SCRIPT_DIR, "config", "detection_regions_live.json")
        regions_cfg = cand_live_reg if os.path.exists(cand_live_reg) else os.path.join(SCRIPT_DIR, "config", "detection_regions.json")
    else:
        regions_cfg = os.path.join(SCRIPT_DIR, "config", "detection_regions.json")

    logger.info("==================================================")
    logger.info("  GUNNY BALLS INDUSTRIAL INSPECTION PIPELINE      ")
    logger.info("==================================================")
    device = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
    logger.info(f"Compute Hardware:     {device}")
    logger.info(f"Camera Backend:       {backend.upper()}")
    logger.info(f"Camera Config:        {cfg_path}")
    logger.info(f"Region Filter Config: {regions_cfg}")
    logger.info(f"Model Path:           {args.model}")
    logger.info(f"Tracking Enabled:     {enable_tracking} (ByteTrack)")
    logger.info(f"Confidence Threshold: {args.conf}")
    logger.info(f"Quorum Condition:     >= {args.min_count} balls AND each > {args.min_mm} mm")
    logger.info(f"Confirmation:         {args.confirm_frames} consecutive frames (One-Shot)")
    logger.info(f"PLC Execution Mode:   {'DRY RUN / SIMULATION' if dry_run_plc else 'LIVE HARDWARE'}")
    logger.info("==================================================\n")

    # 1. Initialize YOLO Detector with Integrated Preprocessor
    detector = BallDetector(
        model_path=args.model,
        imgsz=640,
        enable_preprocessing=True,
        clahe_clip_limit=2.5,
        sharpen_strength=0.8,
        filter_config_path=regions_cfg
    )

    # 2. Initialize Camera Calibrator
    calibrator = CameraCalibrator.load(args.calibration)
    logger.info(f"Calibration loaded: {calibrator.px_per_mm:.4f} px/mm")

    # 3. Initialize ByteTrack Tracker (if enabled)
    tracker = None
    if enable_tracking:
        from src.processing.tracker import BallTracker
        tracker = BallTracker(
            config_path=args.tracker_config,
            show_trails=not args.no_trails
        )
        logger.info(f"ByteTrack Tracker initialized from {args.tracker_config}")

    # 4. Initialize Camera Backend
    camera = None
    if backend == "mvs":
        logger.info("Connecting via Native HIKROBOT MVS SDK...")
        if not find_and_import_mvs_sdk():
            logger.error("MVS SDK Python bindings not found. Please install HIKROBOT MVS.")
            sys.exit(1)
        camera = HikrobotCamera(
            config=cam_cfg,
            camera_ip=args.source or cam_cfg.get("camera_ip", "")
        )
    elif backend == "gentl":
        logger.info("Connecting via GenICam / GenTL Producer...")
        cti_target = args.cti or cam_cfg.get("cti_path") or find_gentl_producer()
        camera = GentlCamera(
            config=cam_cfg,
            camera_ip=args.source or cam_cfg.get("camera_ip"),
            cti_path=cti_target
        )
    elif backend == "video":
        video_src = args.source or os.path.join(SCRIPT_DIR, "..", "gunny_balls_video_test", "input", "live_demo_video.mp4")
        logger.info(f"Opening recorded video file source: {video_src}")
        camera = MockVideoCamera(source=video_src)
    elif backend == "opencv":
        opencv_src = int(args.source) if args.source and args.source.isdigit() else 0
        camera = MockVideoCamera(source=opencv_src)

    if camera is None or not camera.open():
        logger.error(f"Failed to open camera backend '{backend}'")
        sys.exit(1)

    # Wrap live GigE cameras in non-blocking ThreadedCameraReader to guarantee latest frame and zero queue lag
    if backend in ["mvs", "gentl"]:
        from src.camera.threaded_camera import ThreadedCameraReader
        camera = ThreadedCameraReader(camera)

    camera.start()

    # 5. Initialize Live Detector & Tracking Pipeline
    pipeline = JetsonLiveDetector(
        detector=detector,
        calibrator=calibrator,
        camera=camera,
        tracker=tracker,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        min_ball_mm=args.min_mm,
        min_count=args.min_count,
        confirm_frames=args.confirm_frames,
        display_output=display_output,
        dry_run_plc=dry_run_plc,
        show_trails=not args.no_trails
    )

    # 5. Run Processing Loop
    try:
        pipeline.run_loop()
    finally:
        camera.close()
        logger.info("Camera closed. Pipeline terminated cleanly.")


if __name__ == "__main__":
    main()
