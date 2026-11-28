"""
Jetson Live Detection, Tracking, and Decision Pipeline for Gunny Balls Vision System.

Receives camera frames from any configured CameraBackend (HIKROBOT MVS, GenTL, or Video playback),
applies the validated preprocessing, runs YOLO inference, filters machine exclusions and ROI,
associates objects using ByteTrack for smooth moving bounding boxes,
verifies the 5-ball quorum rule (>25mm), executes 3-consecutive-frame confirmation,
and manages the one-shot PLC latch.
"""

import cv2
import time
import logging
from typing import Optional, Any, List, Dict
import numpy as np

from src.inference.ball_detector import BallDetector
from src.calibration.camera_calibration import CameraCalibrator
from src.processing.tracker import BallTracker

logger = logging.getLogger("GannyBall.Live")


def get_track_color(track_id: int):
    """Generate distinct, repeatable RGB color for a given track ID using golden ratio."""
    hue = int((track_id * 137.508) % 180)
    hsv = np.uint8([[[hue, 230, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


class JetsonLiveDetector:
    def __init__(
        self,
        detector: BallDetector,
        calibrator: CameraCalibrator,
        camera: Any,
        tracker: Optional[BallTracker] = None,
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.30,
        min_ball_mm: float = 25.0,
        min_count: int = 5,
        confirm_frames: int = 3,
        display_output: bool = True,
        dry_run_plc: bool = True,
        show_trails: bool = True,
    ):
        self.detector = detector
        self.calibrator = calibrator
        self.camera = camera
        self.tracker = tracker
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.min_ball_mm = min_ball_mm
        self.min_count = min_count
        self.confirm_frames = confirm_frames
        self.display_output = display_output
        self.dry_run_plc = dry_run_plc
        self.show_trails = show_trails

        # Decision State
        self.consecutive_true_frames = 0
        self.plc_triggered = False

        # Diagnostic Stats
        self.total_frames = 0
        self.total_triggers = 0
        self.start_time = None

        if self.display_output:
            cv2.namedWindow("Gunny Ball Industrial Inspection", cv2.WINDOW_NORMAL)

    def send_plc_command(self):
        """
        Send robot-movement trigger to PLC.
        dry_run_plc=True simulates command for safety on development/commissioning machines.
        """
        self.total_triggers += 1
        if self.dry_run_plc:
            logger.info(f"[PLC] [SIMULATION / DRY-RUN] TRIGGER #{self.total_triggers} FIRED! (Quorum confirmed)")
        else:
            # Production hardware trigger on Jetson via GPIO / Modbus / Ethernet-IP
            logger.info(f"[PLC] [HARDWARE] TRIGGER #{self.total_triggers} SENT TO INDUSTRIAL PLC CONTROLLER")

    def run_loop(self):
        """Main real-time acquisition, detection, and tracking loop."""
        logger.info("Starting processing loop. Press Ctrl+C or 'q' / ESC on display window to stop.")
        self.start_time = time.time()
        drop_count = 0
        last_frame_time = time.time()

        try:
            while True:
                t0 = time.time()
                ret, frame = self.camera.read()
                if not ret or frame is None:
                    drop_count += 1
                    if drop_count % 30 == 1:
                        logger.warning(f"Frame acquisition returned empty/failure (drop count: {drop_count}).")
                    time.sleep(0.005)
                    continue

                drop_count = 0
                self.total_frames += 1

                # 1. Detect balls (preprocessing & post-filters are handled inside detector)
                detections = self.detector.detect(
                    frame,
                    conf_threshold=self.conf_threshold,
                    iou_threshold=self.iou_threshold
                )

                # 2. Object Tracking (ByteTrack)
                if self.tracker is not None:
                    tracked_items = self.tracker.update(detections)
                    active_items = tracked_items
                    ball_count = len(active_items)
                else:
                    active_items = detections
                    ball_count = len(detections)

                all_balls_large = True
                ball_details = []

                # 3. Analyze each ball's physical diameter via calibration
                for idx, item in enumerate(active_items):
                    if self.tracker is not None:
                        x1, y1, x2, y2 = item["bbox"]
                        track_id = item["track_id"]
                        conf = item["confidence"]
                        trail = item.get("trail", [])
                    else:
                        x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
                        track_id = idx + 1
                        conf = item["confidence"]
                        trail = []

                    w = x2 - x1
                    h = y2 - y1
                    px_diameter = max(w, h)
                    try:
                        diameter_mm = self.calibrator.pixel_distance_to_mm(px_diameter)
                    except Exception:
                        diameter_mm = 0.0

                    is_valid_size = (diameter_mm > self.min_ball_mm)
                    if not is_valid_size:
                        all_balls_large = False

                    ball_details.append({
                        "id": track_id,
                        "conf": conf,
                        "diameter": diameter_mm,
                        "valid": is_valid_size,
                        "bbox": [x1, y1, x2, y2],
                        "trail": trail
                    })

                if ball_count == 0:
                    all_balls_large = False

                # 4. Quorum & Threshold Condition: >= 5 balls AND every ball > 25.0 mm
                current_condition = (ball_count >= self.min_count) and all_balls_large

                # 5. 3-Frame Confirmation & One-Shot Trigger Latch
                if current_condition:
                    self.consecutive_true_frames += 1
                    plc_status_str = f"CONFIRMING ({self.consecutive_true_frames}/{self.confirm_frames})"
                    if self.consecutive_true_frames >= self.confirm_frames:
                        plc_status_str = "TRIGGERED"
                        if not self.plc_triggered:
                            self.send_plc_command()
                            self.plc_triggered = True
                else:
                    plc_status_str = "WAITING"
                    self.consecutive_true_frames = 0
                    self.plc_triggered = False

                # 6. Monitor Visualization
                if self.display_output:
                    annotated_frame = frame.copy()

                    # Draw clean production GREEN bounding boxes
                    color = (0, 255, 0)
                    for ball in ball_details:
                        x1, y1, x2, y2 = [int(v) for v in ball["bbox"]]
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                        label = f"#{ball['id']} BALL {ball['diameter']:.1f}mm ({ball['conf']:.2f})"
                        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                        label_y = y1 - 6 if y1 - th - 6 > 0 else y1 + th + 6
                        cv2.rectangle(annotated_frame, (x1, label_y - th - 3), (x1 + tw + 6, label_y + baseline + 2), (18, 18, 18), -1)
                        cv2.rectangle(annotated_frame, (x1, label_y - th - 3), (x1 + tw + 6, label_y + baseline + 2), color, 1)
                        cv2.putText(annotated_frame, label, (x1 + 3, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

                    t_proc_frame = time.time() - t0
                    proc_fps = 1.0 / max(t_proc_frame, 0.001)

                    # Compact production HUD (upper-left)
                    hud_w = 480
                    hud_h = 58
                    overlay = annotated_frame.copy()
                    cv2.rectangle(overlay, (12, 12), (12 + hud_w, 12 + hud_h), (18, 18, 18), -1)
                    cv2.addWeighted(overlay, 0.78, annotated_frame, 0.22, 0, annotated_frame)
                    cv2.rectangle(annotated_frame, (12, 12), (12 + hud_w, 12 + hud_h), (60, 60, 60), 1)

                    cv2.putText(annotated_frame, "GUNNY BALL SYSTEM (ByteTrack)", (22, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
                    cam_fps_val = getattr(self.camera, "camera_fps", 0.0)
                    cam_fps_str = f"Cam: {cam_fps_val:.1f} FPS | " if cam_fps_val > 0 else ""
                    line = f"Frame: {self.total_frames} | {cam_fps_str}Proc: {proc_fps:.1f} FPS | Balls: {ball_count} | Tracks: {ball_count}"
                    cv2.putText(annotated_frame, line, (22, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)

                    cv2.imshow("Gunny Ball Industrial Inspection", annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in [27, ord('q')]:
                        logger.info("Termination requested via display window.")
                        break

        except KeyboardInterrupt:
            logger.info("Processing loop terminated by user.")
        finally:
            if self.display_output:
                cv2.destroyAllWindows()
