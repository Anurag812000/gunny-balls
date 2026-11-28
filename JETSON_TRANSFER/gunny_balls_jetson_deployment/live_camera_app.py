#!/usr/bin/env python3
"""
Gunny Balls Real-Time Low-Latency Live Camera Inspection Pipeline

Designed for HIKROBOT MV-CS050-10GC GigE Vision Camera over Gigabit Ethernet.
Eliminates camera queue latency and display stutter via a decoupled multi-threaded architecture:
  1. Camera Thread: Continuous frame grabbing at full hardware speed (23+ FPS),
     dropping stale frames to ensure zero buffer delay.
  2. Inference Worker Thread: Runs smart optical preprocessing (LAB CLAHE 2.5 + Unsharp 0.8),
     YOLOv11s final_model.pt at native 960px, and native 2448x2048 spatial filtering asynchronously.
  3. Real-Time Display & Tracking Loop: Runs at full camera frame rate (23-30 FPS)
     using ByteTrack Kalman filter interpolation for butter-smooth moving bounding boxes.
"""

import os
import sys
import time
import json
import logging
import argparse
import threading
from typing import Optional, List, Dict, Any
import numpy as np
import cv2
from ultralytics import YOLO

# Add deployment directory to Python path
DEP_ROOT = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.dirname(DEP_ROOT)
if DEP_ROOT not in sys.path:
    sys.path.insert(0, DEP_ROOT)

from src.camera.hikrobot_camera import HikrobotCamera
from src.camera.threaded_camera import ThreadedCameraReader
from src.preprocessing.preprocessing import GunnyBallPreprocessor
from src.processing.post_filters import DetectionFilterManager
from src.processing.tracker import BallTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("GannyBall.LiveCamera")


class LowLatencyInferenceWorker:
    """
    Background worker running preprocessing and YOLO inference asynchronously.
    Prevents display stutter and keeps the live camera feed moving in real-time.
    """
    def __init__(
        self,
        model_path: str,
        filter_config_path: str,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.30,
        imgsz: int = 960,
        clahe_clip: float = 2.5,
        sharpen_strength: float = 0.8
    ):
        logger.info(f"Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        # Select active computing device (RTX 4050 CUDA if available)
        import torch
        if torch.cuda.is_available():
            self.device = "cuda:0"
            logger.info(f"CUDA Available: Using GPU [{torch.cuda.get_device_name(0)}] for acceleration.")
            self.model.to(self.device)
        else:
            self.device = "cpu"
            logger.warning("CUDA not available in current environment! Running on CPU fallback.")

        self.filter_mgr = DetectionFilterManager(filter_config_path)
        self.preprocessor = GunnyBallPreprocessor(
            clahe_clip_limit=clahe_clip,
            tile_grid_size=(8, 8),
            sharpen_strength=sharpen_strength
        )
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz

        # Thread synchronization
        self.lock = threading.Lock()
        self.latest_frame_to_process: Optional[np.ndarray] = None
        self.new_frame_event = threading.Event()
        self.latest_detections: List[Dict[str, Any]] = []
        self.detection_seq: int = 0
        self.inference_latency_ms: float = 0.0
        self.inference_fps: float = 0.0
        self.total_inferences: int = 0

        # Warmup model once during initialization
        logger.info("Warming up YOLO model for fast inference...")
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        _ = self.model.predict(
            dummy,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        logger.info("YOLO model warmed up and ready on " + str(self.device))

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="InferenceWorker")
        self._thread.start()
        logger.info("Inference worker thread started.")

    def stop(self):
        self.running = False
        self.new_frame_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        logger.info("Inference worker stopped.")

    def submit_frame(self, frame: np.ndarray):
        """Submit the latest camera frame for background AI inference (overwrites older unstarted frames)."""
        with self.lock:
            self.latest_frame_to_process = frame
        self.new_frame_event.set()

    def get_latest_detections(self) -> (List[Dict[str, Any]], float, float, int):
        """Retrieve latest detected ball boxes, inference latency, FPS, and detection sequence number."""
        with self.lock:
            return list(self.latest_detections), self.inference_latency_ms, self.inference_fps, self.detection_seq

    def _worker_loop(self):
        import torch
        cuda_avail = torch.cuda.is_available()

        while self.running:
            self.new_frame_event.wait(timeout=0.1)
            if not self.running:
                break

            self.new_frame_event.clear()
            with self.lock:
                frame = self.latest_frame_to_process
                self.latest_frame_to_process = None

            if frame is None:
                continue

            t0 = time.perf_counter()
            h_orig, w_orig = frame.shape[:2]

            # 1. Smart Preprocessing:
            # Scale to 960px width with fast bilinear interpolation (~2.7ms vs ~21ms INTER_AREA)
            scale = self.imgsz / float(w_orig)
            h_scaled = int(h_orig * scale)
            w_scaled = self.imgsz
            scaled_frame = cv2.resize(frame, (w_scaled, h_scaled), interpolation=cv2.INTER_LINEAR)

            # Apply LAB CLAHE + Unsharp Masking on 960px image (~20ms vs ~150ms on full 5MP)
            enhanced = self.preprocessor.process(scaled_frame)

            # 2. YOLO GPU Inference (RTX 4050)
            if cuda_avail:
                torch.cuda.synchronize()

            results = self.model.predict(
                enhanced,
                imgsz=self.imgsz,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                device=self.device,
                verbose=False
            )[0]

            if cuda_avail:
                torch.cuda.synchronize()

            raw_detections = []
            if results.boxes is not None and len(results.boxes) > 0:
                inv_scale = 1.0 / scale
                for b in results.boxes:
                    conf_val = float(b.conf[0])
                    sx1, sy1, sx2, sy2 = b.xyxy[0].tolist()
                    # Remap coordinates back to native camera space (e.g. 2448x2048)
                    x1 = sx1 * inv_scale
                    y1 = sy1 * inv_scale
                    x2 = sx2 * inv_scale
                    y2 = sy2 * inv_scale
                    bw, bh = x2 - x1, y2 - y1
                    raw_detections.append({
                        "class_id": int(b.cls[0]),
                        "confidence": conf_val,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "center_x": (x1 + x2) / 2.0, "center_y": (y1 + y2) / 2.0,
                        "width_px": bw, "height_px": bh,
                        "area_px": bw * bh,
                        "aspect_ratio": bw / max(bh, 1.0)
                    })

            # 3. Native Spatial Post-Filtering (Exclusion Zones + Pan ROI + Geometry)
            accepted_detections, _ = self.filter_mgr.filter_detections(
                raw_detections,
                apply_exclusion=True,
                apply_roi=True,
                apply_geom=True
            )

            dt_ms = (time.perf_counter() - t0) * 1000.0
            inf_fps = 1000.0 / max(dt_ms, 0.001)

            with self.lock:
                self.latest_detections = accepted_detections
                self.detection_seq += 1
                self.inference_latency_ms = dt_ms
                self.inference_fps = inf_fps
                self.total_inferences += 1


class LiveCameraRunner:
    def __init__(
        self,
        camera_ip: str = "192.168.10.10",
        serial_number: str = "",
        model_path: str = "models/deployment_model/final_model.pt",
        filter_config: str = "config/detection_regions_live.json",
        tracker_config: str = "config/tracker_config.yaml",
        exposure_us: int = 35000,
        gain_db: float = 0.0,
        conf_thresh: float = 0.15,
        iou_thresh: float = 0.55,
        imgsz: int = 960,
        video_fallback: Optional[str] = None
    ):
        self.camera_ip = camera_ip
        self.serial_number = serial_number
        self.exposure_us = exposure_us
        self.gain_db = gain_db
        self.video_fallback = video_fallback

        resolved_model = model_path if os.path.isabs(model_path) else os.path.join(DEP_ROOT, model_path)
        if not os.path.exists(resolved_model):
            resolved_model = os.path.join(ROOT_DIR, "final_model.pt")

        resolved_filter = filter_config if os.path.isabs(filter_config) else os.path.join(DEP_ROOT, filter_config)
        resolved_tracker = tracker_config if os.path.isabs(tracker_config) else os.path.join(DEP_ROOT, tracker_config)

        # 1. Tracker (ByteTrack)
        self.tracker = BallTracker(
            config_path=resolved_tracker,
            track_high_thresh=conf_thresh,
            track_low_thresh=0.15,
            track_buffer=20,
            show_trails=False
        )

        # 2. Asynchronous AI Worker
        self.worker = LowLatencyInferenceWorker(
            model_path=resolved_model,
            filter_config_path=resolved_filter,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            imgsz=imgsz,
            clahe_clip=2.5,
            sharpen_strength=0.8
        )

        # 3. Camera Reader
        self.cam_reader: Optional[ThreadedCameraReader] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_video_mode = bool(video_fallback and os.path.exists(video_fallback))

    def connect_camera(self, max_retries: int = 25, retry_interval_s: float = 1.5) -> bool:
        if self.is_video_mode:
            logger.info(f"Running in video playback simulation mode: {self.video_fallback}")
            self.cap = cv2.VideoCapture(self.video_fallback)
            return self.cap.isOpened()

        logger.info("=" * 65)
        logger.info("   INITIALIZING HIKROBOT GIGE CAMERA CONNECTION")
        logger.info("=" * 65)
        logger.info(f"Target Camera IP:   {self.camera_ip}")
        logger.info(f"Exposure Time:      {self.exposure_us} us")
        logger.info(f"Analog Gain:        {self.gain_db} dB")
        logger.info("=" * 65)

        for attempt in range(1, max_retries + 1):
            discovered = HikrobotCamera.enumerate_cameras()
            if discovered:
                logger.info(f"Found {len(discovered)} camera(s) on network:")
                for c in discovered:
                    logger.info(f"   -> Model: {c.get('model_name')}, IP: {c.get('current_ip')}, Serial: {c.get('serial_number')}")
                break

            logger.info(f"Waiting for HIKROBOT camera on Ethernet... (Attempt {attempt}/{max_retries})")
            time.sleep(retry_interval_s)

        cam_cfg = {
            "camera_ip": self.camera_ip,
            "serial_number": self.serial_number,
            "exposure_us": self.exposure_us,
            "gain_db": self.gain_db,
            "timeout_ms": 1000
        }

        try:
            raw_cam = HikrobotCamera(config=cam_cfg)
            self.cam_reader = ThreadedCameraReader(raw_cam)
            if self.cam_reader.open() and self.cam_reader.start():
                logger.info("Successfully established hardware connection with HIKROBOT camera!")
                return True
        except Exception as e:
            logger.error(f"Error connecting to camera: {e}")

        return False

    def run(self):
        if not self.connect_camera():
            logger.error("\nCould not connect to HIKROBOT camera.")
            logger.error("Troubleshooting Checklist:")
            logger.error("  1. Ensure the camera Ethernet cable is firmly plugged into the laptop.")
            logger.error("  2. Ensure your laptop's Ethernet adapter is configured to static IP (e.g., 192.168.10.1 / Subnet 255.255.255.0).")
            logger.error("  3. Ensure the camera is powered ON (LED indicator lit).")
            logger.error("  4. You can also test the UI with: python run_live_camera.py --video Video_20261007155055009.avi")
            return

        self.worker.start()

        window_name = "Gunny Ball Live Camera - final_model.pt (Press 'q' to exit)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1224, 820)

        snapshot_dir = os.path.join(ROOT_DIR, "snapshots")
        os.makedirs(snapshot_dir, exist_ok=True)

        logger.info("\n" + "=" * 65)
        logger.info("   LIVE INSPECTION STARTED (SMOOTH 25-30 FPS REAL-TIME)")
        logger.info("=" * 65)
        logger.info("CONTROLS:")
        logger.info("  [SPACE]   : Pause / Resume live view")
        logger.info("  [S]       : Save snapshot of current live frame with bounding boxes")
        logger.info("  [Q / ESC] : Close application")
        logger.info("=" * 65 + "\n")

        paused = False
        frame_idx = 0
        prev_display_time = time.time()
        display_fps = 0.0

        try:
            while True:
                t_loop = time.time()

                if not paused:
                    if self.cam_reader is not None:
                        ret, raw_frame = self.cam_reader.read()
                        cam_fps = getattr(self.cam_reader, "camera_fps", 23.1)
                    elif self.cap is not None:
                        ret, raw_frame = self.cap.read()
                        if not ret:
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, raw_frame = self.cap.read()
                        cam_fps = self.cap.get(cv2.CAP_PROP_FPS) or 23.1
                    else:
                        ret, raw_frame = False, None
                        cam_fps = 0.0

                    if not ret or raw_frame is None:
                        time.sleep(0.005)
                        continue

                    frame_idx += 1

                    # Submit frame to background AI inference (non-blocking)
                    self.worker.submit_frame(raw_frame)

                    # Get latest AI detections from background worker
                    latest_dets, inf_lat_ms, inf_fps, seq = self.worker.get_latest_detections()

                    # Only update ByteTrack tracker when a fresh inference result arrives
                    if 'last_seq' not in locals() or seq != last_seq:
                        tracked_balls = self.tracker.update(latest_dets)
                        last_seq = seq
                    ball_count = len(tracked_balls) if 'tracked_balls' in locals() else 0

                    # Downscale for display presentation with fast bilinear interpolation (1.5ms vs 15ms)
                    h_orig, w_orig = raw_frame.shape[:2]
                    out_w, out_h = 1224, 1024
                    display_img = cv2.resize(raw_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                    sx = out_w / float(w_orig)
                    sy = out_h / float(h_orig)

                    # Render Pure Green Bounding Boxes
                    if 'tracked_balls' in locals():
                        for ball in tracked_balls:
                            if "bbox" in ball:
                                bx1, by1, bx2, by2 = ball["bbox"]
                            else:
                                bx1, by1, bx2, by2 = ball["x1"], ball["y1"], ball["x2"], ball["y2"]

                            x1 = int(bx1 * sx)
                            y1 = int(by1 * sy)
                            x2 = int(bx2 * sx)
                            y2 = int(by2 * sy)
                            track_id = ball.get("track_id", 0)
                            conf = ball.get("confidence", 0.0)

                            # Clean green box (0, 255, 0), thickness 2
                            cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                            # Compact dark label tag with green text
                            lbl = f"#{track_id} BALL {conf:.2f}"
                            (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
                            tag_y1 = max(0, y1 - lh - 6)
                            cv2.rectangle(display_img, (x1, tag_y1), (x1 + lw + 6, y1), (15, 15, 15), -1)
                            cv2.rectangle(display_img, (x1, tag_y1), (x1 + lw + 6, y1), (0, 255, 0), 1)
                            cv2.putText(display_img, lbl, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 1, cv2.LINE_AA)

                    # Display FPS calculation
                    dt_disp = t_loop - prev_display_time
                    prev_display_time = t_loop
                    if dt_disp > 0:
                        display_fps = 0.9 * display_fps + 0.1 * (1.0 / dt_disp)

                    # Render Minimal Top HUD
                    quorum_reached = ball_count >= 5
                    status_col = (0, 255, 0) if quorum_reached else ((0, 255, 255) if ball_count > 0 else (0, 0, 255))
                    status_text = "QUORUM MET (>=5)" if quorum_reached else (f"COUNT: {ball_count} (<5)" if ball_count > 0 else "NO BALLS")

                    cv2.rectangle(display_img, (10, 10), (560, 85), (20, 20, 20), -1)
                    cv2.rectangle(display_img, (10, 10), (560, 85), (0, 255, 0), 1)

                    cv2.putText(
                        display_img,
                        f"LIVE: {display_fps:4.1f} FPS | CAMERA: {cam_fps:4.1f} FPS | DEV: {self.worker.device}",
                        (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA
                    )
                    cv2.putText(
                        display_img,
                        f"STATUS: {status_text} | AI INFERENCE: {inf_lat_ms:4.1f} ms ({inf_fps:4.1f} FPS)",
                        (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_col, 2, cv2.LINE_AA
                    )
                    cv2.putText(
                        display_img,
                        f"MODEL: final_model.pt @ 960px | conf=0.15 iou=0.55",
                        (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 180), 1, cv2.LINE_AA
                    )

                    cv2.imshow(window_name, display_img)

                key = cv2.waitKey(1) & 0xFF
                if key in [ord("q"), ord("Q"), 27]:
                    break
                elif key == ord(" "):
                    paused = not paused
                    print("Live View " + ("PAUSED" if paused else "RESUMED"))
                elif key in [ord("s"), ord("S")]:
                    snap_time = time.strftime("%Y%m%d_%H%M%S")
                    snap_path = os.path.join(snapshot_dir, f"live_snapshot_{snap_time}.jpg")
                    cv2.imwrite(snap_path, display_img)
                    logger.info(f"Saved snapshot to: {snap_path}")

        finally:
            self.worker.stop()
            if self.cam_reader is not None:
                self.cam_reader.stop()
            if self.cap is not None:
                self.cap.release()
            cv2.destroyAllWindows()
            logger.info("Live inspection closed cleanly.")


def main():
    parser = argparse.ArgumentParser(description="Gunny Balls Real-Time Live Camera Vision System")
    parser.add_argument("--camera-ip", type=str, default="192.168.10.10", help="Camera GigE IP address")
    parser.add_argument("--serial", type=str, default="", help="Camera serial number (optional)")
    parser.add_argument("--model", type=str, default="models/deployment_model/final_model.pt", help="Path to final_model.pt")
    parser.add_argument("--conf", type=float, default=0.15, help="YOLO detection confidence threshold (default: 0.15)")
    parser.add_argument("--iou", type=float, default=0.55, help="NMS IoU threshold (default: 0.55)")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference resolution (default: 960)")
    parser.add_argument("--exposure-us", "--exposure", dest="exposure", type=int, default=35000, help="Camera exposure in microseconds (default: 35000)")
    parser.add_argument("--gain", type=float, default=0.0, help="Camera analog gain in dB (default: 0.0)")
    parser.add_argument("--video", type=str, default=None, help="Optional video file for simulation / testing")

    args = parser.parse_args()

    runner = LiveCameraRunner(
        camera_ip=args.camera_ip,
        serial_number=args.serial,
        model_path=args.model,
        exposure_us=args.exposure,
        gain_db=args.gain,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        video_fallback=args.video
    )
    runner.run()


if __name__ == "__main__":
    main()
