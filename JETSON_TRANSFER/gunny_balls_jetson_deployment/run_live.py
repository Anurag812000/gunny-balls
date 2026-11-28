"""
Gunny Balls Live Industrial Inspection Application
Connects to HIKROBOT MV-CS050-10GC GigE Vision camera, executes validated
optical preprocessing, primary YOLO detection, high-resolution pan-crop recovery,
strict false-positive filtering, and ByteTrack continuous tracking.

Clean Production Display:
  - GREEN bounding boxes ONLY
  - Format: ID {id} | {conf:.2f}
  - Minimal HUD: Camera FPS, Pipeline FPS, Ball Count, Active Tracks
"""

import os
import sys
import time
import json
import argparse
import logging
import csv
from typing import Optional, List, Dict, Any
import numpy as np
import cv2
from ultralytics import YOLO

# Add deployment directory to Python path
DEP_ROOT = os.path.abspath(os.path.dirname(__file__))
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
logger = logging.getLogger("GannyBall.LiveApp")

# Pan crop region in 2448x2048 native camera space
PAN_X_MIN, PAN_Y_MIN = 130, 60
PAN_X_MAX, PAN_Y_MAX = 2400, 2040

# Scraper high-speed ejection zone
SCRAPER_ZONE = {"x1": 350, "y1": 1350, "x2": 950, "y2": 1950}

def suppress_duplicates(dets: List[Dict[str, Any]], iou_thresh: float = 0.40, dist_thresh: float = 45.0) -> List[Dict[str, Any]]:
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d["confidence"], reverse=True)
    kept = []
    for d in dets:
        is_dup = False
        for k in kept:
            dist = np.hypot(d["center_x"] - k["center_x"], d["center_y"] - k["center_y"])
            if dist < dist_thresh:
                is_dup = True
                break
            xx1 = max(d["x1"], k["x1"])
            yy1 = max(d["y1"], k["y1"])
            xx2 = min(d["x2"], k["x2"])
            yy2 = min(d["y2"], k["y2"])
            w = max(0.0, xx2 - xx1)
            h = max(0.0, yy2 - yy1)
            inter = w * h
            union = d["area_px"] + k["area_px"] - inter
            if union > 0 and (inter / union) > iou_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(d)
    return kept

class LiveInspectionPipeline:
    def __init__(
        self,
        model_path: str,
        camera_backend: str = "mvs",
        video_path: Optional[str] = None,
        conf: float = 0.30,
        imgsz: int = 640,
        enable_recovery: bool = True,
        recovery_conf: float = 0.22,
        recovery_imgsz: int = 960,
        recovery_every: int = 3,
        config_path: str = "config/detection_regions_live.json",
        metrics_log: Optional[str] = None
    ):
        self.conf = conf
        self.imgsz = imgsz
        self.enable_recovery = enable_recovery
        self.recovery_conf = recovery_conf
        self.recovery_imgsz = recovery_imgsz
        self.recovery_every = recovery_every
        self.metrics_log = metrics_log

        # 1. Load YOLO Model
        resolved_model = model_path
        if not os.path.isabs(resolved_model):
            resolved_model = os.path.join(DEP_ROOT, model_path)
        logger.info(f"Loading YOLO Model: {resolved_model}")
        import torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(resolved_model)
        if torch.cuda.is_available():
            logger.info(f"CUDA Available: Using GPU [{torch.cuda.get_device_name(0)}] for acceleration.")
            self.model.to(self.device)
        else:
            logger.warning("CUDA not available! Running on CPU fallback.")

        # 2. Preprocessor (CLAHE 2.5 + Sharpen 0.8)
        self.preprocessor = GunnyBallPreprocessor(clahe_clip_limit=2.5, sharpen_strength=0.8)
        self.recovery_preprocessor = GunnyBallPreprocessor(clahe_clip_limit=3.0, sharpen_strength=0.8)

        # 3. Post Filter Manager (ROI & Machine Exclusions)
        resolved_cfg = config_path
        if not os.path.isabs(resolved_cfg):
            resolved_cfg = os.path.join(DEP_ROOT, config_path)
        self.filter_mgr = DetectionFilterManager(resolved_cfg)

        # 4. ByteTrack Tracker
        tracker_cfg = os.path.join(DEP_ROOT, "config", "tracker_config.yaml")
        self.tracker = BallTracker(
            config_path=tracker_cfg,
            track_high_thresh=conf,
            track_low_thresh=min(recovery_conf, 0.18),
            track_buffer=20,
            show_trails=False  # Production: NO trails
        )

        # 5. Initialize Camera
        self.camera_backend = camera_backend
        if camera_backend.lower() == "mvs":
            cam_cfg_path = os.path.join(DEP_ROOT, "config", "camera_config_live.json")
            with open(cam_cfg_path, "r", encoding="utf-8") as f:
                cam_cfg = json.load(f)
            raw_cam = HikrobotCamera(config=cam_cfg)
            self.cam = ThreadedCameraReader(raw_cam)
            if not self.cam.open() or not self.cam.start():
                logger.error("Failed to connect to HIKROBOT camera.")
                raise RuntimeError("HIKROBOT camera connection failed.")
            logger.info("Connected to HIKROBOT MV-CS050-10GC GigE Camera via MVS SDK.")
        elif camera_backend.lower() == "video":
            if not video_path or not os.path.exists(video_path):
                raise FileNotFoundError(f"Video file not found: {video_path}")
            self.cap = cv2.VideoCapture(video_path)
            self.cam = None
            logger.info(f"Using video playback: {video_path}")
        else:
            raise ValueError(f"Unknown camera backend: {camera_backend}")

        # Metrics logging setup
        self.metrics_file = None
        self.metrics_writer = None
        if self.metrics_log:
            os.makedirs(os.path.dirname(os.path.abspath(self.metrics_log)), exist_ok=True)
            self.metrics_file = open(self.metrics_log, "w", newline="", encoding="utf-8")
            self.metrics_writer = csv.writer(self.metrics_file)
            self.metrics_writer.writerow([
                "frame_id", "timestamp", "camera_fps", "pipeline_fps",
                "ball_count", "active_tracks", "recovery_invoked",
                "primary_count", "recovered_count", "latency_ms"
            ])

        # State tracking
        self.frame_count = 0
        self.prev_gray = None
        self.prev_ball_count = 0
        self.recent_weak_candidates = 0

    def read_frame(self) -> Optional[np.ndarray]:
        if self.cam is not None:
            ret, frame = self.cam.read()
            return frame if ret else None
        elif hasattr(self, "cap") and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            return frame if ret else None
        return None

    def should_trigger_recovery(self, frame_id: int, current_gray: np.ndarray, primary_count: int, weak_candidates: int) -> bool:
        """Determines whether recovery inference is warranted on this frame."""
        if not self.enable_recovery:
            return False
            
        # 1. Periodic schedule
        if self.recovery_every > 0 and (frame_id % self.recovery_every == 0):
            return True
            
        # 2. Smart condition: sudden drop in detected ball count
        if primary_count < self.prev_ball_count and self.prev_ball_count >= 3:
            return True
            
        # 3. Smart condition: weak candidate observed in primary pass
        if weak_candidates > 0:
            return True
            
        # 4. Smart condition: high motion in scraper zone
        if self.prev_gray is not None:
            scraper_diff = cv2.absdiff(
                current_gray[SCRAPER_ZONE["y1"]:SCRAPER_ZONE["y2"], SCRAPER_ZONE["x1"]:SCRAPER_ZONE["x2"]],
                self.prev_gray[SCRAPER_ZONE["y1"]:SCRAPER_ZONE["y2"], SCRAPER_ZONE["x1"]:SCRAPER_ZONE["x2"]]
            )
            if np.mean(scraper_diff) > 8.0:
                return True
                
        return False

    def process_frame(self, frame: np.ndarray) -> (np.ndarray, Dict[str, Any]):
        t0 = time.time()
        self.frame_count += 1
        h_orig, w_orig = frame.shape[:2]
        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Primary Preprocessing & Detection (Full-Frame)
        proc_full = self.preprocessor.process(frame)
        res_primary = self.model.predict(
            proc_full,
            conf=min(self.conf, 0.20), # inspect down to 0.20 to catch weak candidates
            imgsz=self.imgsz,
            device=self.device,
            verbose=False
        )[0]

        primary_accepted = []
        weak_cands = 0
        if res_primary.boxes is not None and len(res_primary.boxes) > 0:
            for b in res_primary.boxes:
                conf = float(b.conf[0])
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                bw, bh = bx2 - bx1, by2 - by1
                cand = {
                    "class_id": int(b.cls[0]),
                    "confidence": conf,
                    "x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
                    "center_x": (bx1 + bx2) / 2.0, "center_y": (by1 + by2) / 2.0,
                    "width_px": bw, "height_px": bh,
                    "area_px": bw * bh,
                    "aspect_ratio": bw / bh if bh > 0 else 1.0
                }
                if conf >= self.conf:
                    primary_accepted.append(cand)
                elif conf >= 0.18:
                    weak_cands += 1

        # Filter Primary Detections
        primary_valid, _ = self.filter_mgr.filter_detections(
            primary_accepted, apply_exclusion=True, apply_roi=True, apply_geom=True
        )
        primary_valid = suppress_duplicates(primary_valid)

        # 2. Recovery Pass (Pan ROI Crop)
        recovered_valid = []
        recovery_invoked = self.should_trigger_recovery(self.frame_count, cur_gray, len(primary_valid), weak_cands)

        if recovery_invoked:
            pan_crop = frame[PAN_Y_MIN:PAN_Y_MAX, PAN_X_MIN:PAN_X_MAX]
            proc_crop = self.recovery_preprocessor.process(pan_crop)
            res_rec = self.model.predict(
                proc_crop,
                conf=self.recovery_conf,
                imgsz=self.recovery_imgsz,
                device=self.device,
                verbose=False
            )[0]

            if res_rec.boxes is not None and len(res_rec.boxes) > 0:
                rec_candidates = []
                for b in res_rec.boxes:
                    conf = float(b.conf[0])
                    cx1, cy1, cx2, cy2 = b.xyxy[0].tolist()
                    # Coordinate remapping to full 2448x2048 space
                    gx1 = cx1 + PAN_X_MIN
                    gy1 = cy1 + PAN_Y_MIN
                    gx2 = cx2 + PAN_X_MIN
                    gy2 = cy2 + PAN_Y_MIN
                    gw, gh = gx2 - gx1, gy2 - gy1
                    cand = {
                        "class_id": int(b.cls[0]),
                        "confidence": conf,
                        "x1": gx1, "y1": gy1, "x2": gx2, "y2": gy2,
                        "center_x": (gx1 + gx2) / 2.0, "center_y": (gy1 + gy2) / 2.0,
                        "width_px": gw, "height_px": gh,
                        "area_px": gw * gh,
                        "aspect_ratio": gw / gh if gh > 0 else 1.0
                    }
                    rec_candidates.append(cand)

                rec_filtered, _ = self.filter_mgr.filter_detections(
                    rec_candidates, apply_exclusion=True, apply_roi=True, apply_geom=True
                )

                # Deduplicate against primary detections
                for rc in rec_filtered:
                    dup = False
                    for pc in primary_valid:
                        dist = np.hypot(rc["center_x"] - pc["center_x"], rc["center_y"] - pc["center_y"])
                        if dist < 45.0:
                            dup = True
                            break
                        xx1 = max(rc["x1"], pc["x1"])
                        yy1 = max(rc["y1"], pc["y1"])
                        xx2 = min(rc["x2"], pc["x2"])
                        yy2 = min(rc["y2"], pc["y2"])
                        inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
                        union = rc["area_px"] + pc["area_px"] - inter
                        if union > 0 and (inter / union) > 0.40:
                            dup = True
                            break
                    if not dup:
                        recovered_valid.append(rc)

        # 3. Merge All Confirmed Detections
        all_detections = suppress_duplicates(primary_valid + recovered_valid)

        # 4. ByteTrack Continuous Tracking
        tracked_balls = self.tracker.update(all_detections)

        # 5. Render Clean Production Display (GREEN BOXES ONLY)
        display_frame = frame.copy()
        for ball in tracked_balls:
            if "bbox" in ball:
                bx1, by1, bx2, by2 = [int(v) for v in ball["bbox"]]
            else:
                bx1, by1, bx2, by2 = int(ball["x1"]), int(ball["y1"]), int(ball["x2"]), int(ball["y2"])
            track_id = ball.get("track_id", 0)
            conf_val = ball.get("confidence", 0.0)

            # Strict Production Rendering: PURE GREEN (0, 255, 0), thickness 2
            cv2.rectangle(display_frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
            label = f"ID {track_id} | {conf_val:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(display_frame, (bx1, max(0, by1 - lh - 8)), (bx1 + lw + 6, max(0, by1)), (0, 200, 0), -1)
            cv2.putText(display_frame, label, (bx1 + 3, max(0, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Update previous frame state
        self.prev_gray = cur_gray
        self.prev_ball_count = len(primary_valid)

        latency_ms = (time.time() - t0) * 1000.0
        fps = 1000.0 / latency_ms if latency_ms > 0 else 0

        # Minimal Production HUD
        hud_bg = (20, 20, 20)
        cv2.rectangle(display_frame, (10, 10), (450, 90), hud_bg, -1)
        cv2.rectangle(display_frame, (10, 10), (450, 90), (0, 255, 0), 1)
        cv2.putText(display_frame, f"PIPELINE: {fps:.1f} FPS | LATENCY: {latency_ms:.1f} ms", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display_frame, f"BALL COUNT: {len(tracked_balls)} | ACTIVE TRACKS: {len(tracked_balls)}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        mode_str = f"RECOVERY: {'ACTIVE' if recovery_invoked else 'IDLE'} (+{len(recovered_valid)})"
        cv2.putText(display_frame, mode_str, (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)

        # Log metrics if configured
        if self.metrics_writer:
            self.metrics_writer.writerow([
                self.frame_count, round(time.time(), 3),
                round(getattr(self.cam, "fps", fps), 1) if self.cam else round(fps, 1),
                round(fps, 1), len(tracked_balls), len(tracked_balls),
                recovery_invoked, len(primary_valid), len(recovered_valid), round(latency_ms, 1)
            ])

        stats = {
            "fps": fps,
            "latency_ms": latency_ms,
            "ball_count": len(tracked_balls),
            "primary_count": len(primary_valid),
            "recovered_count": len(recovered_valid),
            "recovery_invoked": recovery_invoked
        }
        return display_frame, stats

    def close(self):
        if self.cam is not None:
            self.cam.stop()
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()
        if self.metrics_file:
            self.metrics_file.close()
        cv2.destroyAllWindows()
        logger.info("Live pipeline shut down cleanly.")

def main():
    parser = argparse.ArgumentParser(description="Gunny Balls Live Industrial Inspection Application")
    parser.add_argument("--camera", type=str, default="mvs", choices=["mvs", "video"], help="Camera backend")
    parser.add_argument("--video", type=str, default="diagnostics/small_ball_live_recovery/live_stream_300.mp4", help="Video path if camera=video")
    parser.add_argument("--model", type=str, default="models/deployment_model/best.pt", help="Path to best.pt")
    parser.add_argument("--conf", type=float, default=0.30, help="Primary detector confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Primary inference image resolution")
    parser.add_argument("--recovery-conf", type=float, default=0.22, help="Recovery detector confidence threshold")
    parser.add_argument("--recovery-imgsz", type=int, default=960, help="Recovery inference image resolution")
    parser.add_argument("--recovery-every", type=int, default=3, help="Run recovery every N frames")
    parser.add_argument("--disable-recovery", action="store_true", help="Disable recovery pass")
    parser.add_argument("--metrics-log", type=str, default=None, help="Path to output metrics CSV")
    parser.add_argument("--no-display", action="store_true", help="Disable display window")
    parser.add_argument("--duration", type=int, default=0, help="Optional duration limit in seconds")
    args = parser.parse_args()

    pipeline = LiveInspectionPipeline(
        model_path=args.model,
        camera_backend=args.camera,
        video_path=args.video,
        conf=args.conf,
        imgsz=args.imgsz,
        enable_recovery=not args.disable_recovery,
        recovery_conf=args.recovery_conf,
        recovery_imgsz=args.recovery_imgsz,
        recovery_every=args.recovery_every,
        metrics_log=args.metrics_log
    )

    if not args.no_display:
        cv2.namedWindow("Gunny Ball Live Inspection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Gunny Ball Live Inspection", 1280, 1024)

    start_time = time.time()
    try:
        while True:
            frame = pipeline.read_frame()
            if frame is None:
                time.sleep(0.005)
                continue

            display_img, stats = pipeline.process_frame(frame)

            if not args.no_display:
                cv2.imshow("Gunny Ball Live Inspection", display_img)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    break

            if args.duration > 0 and (time.time() - start_time) >= args.duration:
                logger.info(f"Duration limit of {args.duration}s reached. Exiting cleanly.")
                break

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received.")
    finally:
        pipeline.close()

if __name__ == "__main__":
    import torch
    import subprocess
    cuda_py = "/usr/bin/python3"
    if not torch.cuda.is_available() and os.path.exists(cuda_py) and os.environ.get("AGY_DELEGATED") != "1":
        env = os.environ.copy()
        env["AGY_DELEGATED"] = "1"
        cmd = [cuda_py, os.path.abspath(__file__)] + sys.argv[1:]
        print(f"[run_live] Automatically delegating to CUDA Python 3.11 environment: {cuda_py}")
        sys.exit(subprocess.call(cmd, env=env))
    main()
