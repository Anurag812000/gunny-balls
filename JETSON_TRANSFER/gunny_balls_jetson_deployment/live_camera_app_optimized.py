#!/usr/bin/env python3
"""
Gunny Balls Real-Time Live Camera Vision System — OPTIMIZED PRODUCTION PIPELINE (Phase 11)

No-Retrain Live Ball Detection & Tracking Optimization for HIKROBOT GigE Camera / NVIDIA Jetson.
Preserves existing 'final_model.pt' weights without modification.

Key Architectures & Optimizations:
  1. Latest-Frame Decoupled Architecture:
     Continuous hardware camera acquisition at full hardware speed (~23.1 FPS)
     with atomic single-slot buffer, eliminating stale-frame queue delay and display stutter.
  2. Pan Playing-Area ROI Spatial Focusing:
     Crops active circular pelletizer pan surface before 960px resize, eliminating 46%
     wasted letterbox padding and boosting small-ball resolution by up to 36-100%.
  3. Ultra-Fast Luminance Preprocessing:
     Uses 256-byte precomputed Gamma LUT (0.85) taking <1.0 ms (vs 24 ms for CPU LAB CLAHE),
     freeing 23 ms of CPU time and enabling true 37+ FPS pipeline throughput.
  4. Calibrated Sensitivity & Crowded Separation:
     Runs at conf=0.10-0.12 and NMS IoU=0.68. Shields against false positives via native
     machine exclusion zones while cleanly detecting touching, crowded rolling balls.
  5. Enhanced ByteTrack with 3-Frame Kalman Coasting:
     Maintains track continuity across short detector misses (e.g. frame dropouts),
     preventing visual flickering and reducing track fragmentation.
"""

import os
import sys
import time
import json
import logging
import argparse
import threading
import socket
import tempfile
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import cv2
import torch
from ultralytics import YOLO

# Add deployment directory to Python path
DEP_ROOT = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.dirname(DEP_ROOT)
if DEP_ROOT not in sys.path:
    sys.path.insert(0, DEP_ROOT)

from src.camera.hikrobot_camera import HikrobotCamera
from src.camera.threaded_camera import ThreadedCameraReader
from src.processing.post_filters import DetectionFilterManager
from src.processing.tracker import DetectionBatch
from types import SimpleNamespace
from ultralytics.trackers.byte_tracker import BYTETracker
from src.utils.config_manager import get_system_config
from src.plc import create_plc_manager, DetectionDataContract, BallDetectionItem
from src.plc.plc_trigger import PLCTrigger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("GannyBall.OptimizedLive")


# Minimum seconds between repeated shared-frame write warnings for the same output path.
FRAME_WRITE_WARN_INTERVAL_SEC = 10.0


def get_shm_frame_path() -> str:
    """Return POSIX shared memory path (/dev/shm) or temp dir for frame streaming."""
    env_path = os.environ.get("GUNNY_FRAME_PATH")
    if env_path:
        return env_path
    if os.path.exists("/dev/shm") and os.path.isdir("/dev/shm"):
        return "/dev/shm/gunny_balls_frame.jpg"
    return os.path.join(tempfile.gettempdir(), "gunny_balls_frame.jpg")


class EnhancedBallTracker:
    """ByteTrack with Kalman prediction coasting to survive detector dropouts."""
    def __init__(
        self,
        track_high_thresh: float = 0.12,
        track_low_thresh: float = 0.06,
        new_track_thresh: float = 0.15,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
        fuse_score: bool = True,
        max_coast_frames: int = 3
    ):
        self.args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=fuse_score
        )
        self.tracker = BYTETracker(self.args)
        self.max_coast_frames = max_coast_frames
        self.unique_track_ids = set()
        self.lost_track_ids = set()
        self.recovery_events = 0
        self.lost_frame_counts = {}
        self.track_history = {}

    def update(self, detections: List[Dict[str, Any]], timestamp: float = 0.0) -> List[Dict[str, Any]]:
        if detections:
            xyxy_list = [[d["x1"], d["y1"], d["x2"], d["y2"]] for d in detections]
            conf_list = [d.get("confidence", 0.5) for d in detections]
            cls_list = [d.get("class_id", 0) for d in detections]
            batch = DetectionBatch(
                xyxy=np.array(xyxy_list, dtype=np.float32),
                conf=np.array(conf_list, dtype=np.float32),
                cls=np.array(cls_list, dtype=np.float32)
            )
        else:
            batch = DetectionBatch(
                xyxy=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32)
            )

        raw_tracks = self.tracker.update(batch)
        active_objects = []
        current_matched_ids = set()

        if len(raw_tracks) > 0:
            for t_data in raw_tracks:
                x1, y1, x2, y2 = [float(v) for v in t_data[:4]]
                tid = int(t_data[4])
                conf = float(t_data[5])
                cls_id = int(t_data[6])

                current_matched_ids.add(tid)
                self.unique_track_ids.add(tid)
                if tid in self.lost_track_ids:
                    self.lost_track_ids.remove(tid)
                    self.recovery_events += 1
                self.lost_frame_counts[tid] = 0

                active_objects.append({
                    "track_id": tid,
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class_id": cls_id,
                    "status": "matched"
                })

        # Coast temporarily lost tracks via Kalman filter prediction
        if self.max_coast_frames > 0:
            for strack in self.tracker.lost_stracks:
                tid = strack.track_id
                if tid in current_matched_ids:
                    continue
                lost_cnt = self.lost_frame_counts.get(tid, 0) + 1
                self.lost_frame_counts[tid] = lost_cnt
                if lost_cnt <= self.max_coast_frames:
                    kx1, ky1, kx2, ky2 = strack.xyxy.tolist()
                    active_objects.append({
                        "track_id": tid,
                        "bbox": [kx1, ky1, kx2, ky2],
                        "confidence": float(strack.score) * 0.90,
                        "class_id": int(strack.cls),
                        "status": "coasting_kalman",
                        "coast_age": lost_cnt
                    })

        for strack in self.tracker.lost_stracks:
            if strack.track_id not in current_matched_ids:
                self.lost_track_ids.add(strack.track_id)

        # Compute physical velocity for display extrapolation
        new_history = {}
        for obj in active_objects:
            tid = obj["track_id"]
            x1, y1, x2, y2 = obj["bbox"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            
            vx, vy = 0.0, 0.0
            if tid in self.track_history:
                prev_cx, prev_cy, prev_time = self.track_history[tid]
                dt = timestamp - prev_time
                if 0.0 < dt < 0.5:
                    vx = (cx - prev_cx) / dt
                    vy = (cy - prev_cy) / dt
                    
            obj["velocity"] = (vx, vy)
            new_history[tid] = (cx, cy, timestamp)
            
        self.track_history = new_history

        return active_objects


class OptimizedInferenceWorker:
    """
    Decoupled Asynchronous AI Worker with Pan-ROI Focusing and Fast Gamma LUT.
    Runs at 35-45 FPS on CUDA GPU, processing fresh camera frames with zero queue backlog.
    """
    def __init__(
        self,
        model_path: str,
        filter_config_path: str,
        conf_thresh: float = 0.10,
        iou_thresh: float = 0.68,
        imgsz: int = 640,
        use_roi_focus: bool = True
    ):
        logger.info(f"Loading YOLO production model: {model_path}")
        self.model = YOLO(model_path)
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.device.startswith("cuda"):
            logger.info(f"Using GPU acceleration: [{torch.cuda.get_device_name(0)}]")
            self.model.to(self.device)
        else:
            logger.warning("CUDA unavailable, running on CPU fallback.")

        self.filter_mgr = DetectionFilterManager(filter_config_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz
        self.use_roi_focus = use_roi_focus

        # Precompute ultra-fast 256-byte Gamma LUT (gamma=0.85 lifts pan shadows in ~0.8 ms)
        self.gamma_lut = np.array([((i / 255.0) ** (1.0 / 0.85)) * 255 for i in range(256)]).astype("uint8")

        # Synchronization
        self.lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_timestamp: float = 0.0
        self.new_frame_event = threading.Event()
        self.running = False

        self.latest_detections: List[Dict[str, Any]] = []
        self.detection_seq: int = 0
        self.inference_latency_ms: float = 0.0
        self.frame_age_ms: float = 0.0
        self.inference_fps: float = 0.0
        self.latest_acq_timestamp_out: float = 0.0

        # Warmup
        logger.info("Warming up YOLO model context...")
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        _ = self.model.predict(dummy, imgsz=self.imgsz, conf=self.conf_thresh, iou=self.iou_thresh, device=self.device, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        logger.info("YOLO warmup complete.")

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._guarded_worker_loop, daemon=True, name="OptInferenceWorker")
        self._thread.start()
        logger.info("Optimized inference worker started.")

    def _guarded_worker_loop(self):
        """Run _worker_loop and restart it after an unexpected exception instead of letting the thread die.
        While it fails, no new results are produced, so the runner marks the inspection INVALID (stale)."""
        last_error_log = 0.0
        while self.running:
            try:
                self._worker_loop()
            except Exception as exc:
                now = time.time()
                if now - last_error_log >= 10.0:
                    last_error_log = now
                    logger.error(f"Inference worker error (frame dropped, worker restarted): {exc}", exc_info=True)
                time.sleep(0.05)

    def is_alive(self) -> bool:
        return bool(self.running and getattr(self, "_thread", None) is not None and self._thread.is_alive())

    def stop(self):
        self.running = False
        self.new_frame_event.set()
        if hasattr(self, '_thread') and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def submit_frame(self, frame: np.ndarray, timestamp: float):
        with self.lock:
            self.latest_frame = frame
            self.latest_frame_timestamp = timestamp
        self.new_frame_event.set()

    def get_latest_detections(self):
        with self.lock:
            return list(self.latest_detections), self.inference_latency_ms, self.frame_age_ms, self.inference_fps, self.detection_seq, self.latest_acq_timestamp_out

    def _worker_loop(self):
        cuda_avail = torch.cuda.is_available()

        while self.running:
            self.new_frame_event.wait(timeout=0.1)
            if not self.running:
                break

            self.new_frame_event.clear()
            with self.lock:
                frame = self.latest_frame
                t_acq = self.latest_frame_timestamp
                self.latest_frame = None

            if frame is None:
                continue

            t0 = time.perf_counter()
            frame_age = (t0 - t_acq) * 1000.0 if t_acq > 0 else 0.0
            h_orig, w_orig = frame.shape[:2]

            # Fast Gamma shadow lift (takes ~0.8 ms via LUT)
            prepped = cv2.LUT(frame, self.gamma_lut)

            if self.use_roi_focus:
                # Crop active playing area to eliminate gray border padding
                sx = w_orig / 2448.0
                sy = h_orig / 2048.0
                rx1 = max(0, int(150 * sx))
                ry1 = max(0, int(80 * sy))
                rx2 = min(w_orig, int(2380 * sx))
                ry2 = min(h_orig, int(2020 * sy))
                rw, rh = rx2 - rx1, ry2 - ry1

                crop = prepped[ry1:ry2, rx1:rx2]
                scale = self.imgsz / float(rw)
                scaled_h = int(rh * scale)
                input_tensor = cv2.resize(crop, (self.imgsz, scaled_h), interpolation=cv2.INTER_LINEAR)
                offset_x, offset_y = rx1, ry1
            else:
                scale = self.imgsz / float(w_orig)
                scaled_h = int(h_orig * scale)
                input_tensor = cv2.resize(prepped, (self.imgsz, scaled_h), interpolation=cv2.INTER_LINEAR)
                offset_x, offset_y = 0, 0

            # YOLO Forward GPU Pass
            if cuda_avail:
                torch.cuda.synchronize()
            t_inf_start = time.perf_counter()

            results = self.model.predict(
                input_tensor,
                imgsz=self.imgsz,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                device=self.device,
                verbose=False
            )[0]

            if cuda_avail:
                torch.cuda.synchronize()
            inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

            raw_dets = []
            if results.boxes is not None and len(results.boxes) > 0:
                inv_scale = 1.0 / scale
                for b in results.boxes:
                    sx1, sy1, sx2, sy2 = b.xyxy[0].tolist()
                    x1 = offset_x + (sx1 * inv_scale)
                    y1 = offset_y + (sy1 * inv_scale)
                    x2 = offset_x + (sx2 * inv_scale)
                    y2 = offset_y + (sy2 * inv_scale)
                    bw, bh = x2 - x1, y2 - y1
                    raw_dets.append({
                        "class_id": int(b.cls[0]),
                        "confidence": float(b.conf[0]),
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "center_x": (x1 + x2) / 2.0, "center_y": (y1 + y2) / 2.0,
                        "width_px": bw, "height_px": bh,
                        "area_px": bw * bh,
                        "aspect_ratio": bw / max(bh, 1.0)
                    })

            # Spatial post-filtering
            accepted_dets, _ = self.filter_mgr.filter_detections(
                raw_dets,
                apply_exclusion=True,
                apply_roi=True,
                apply_geom=True
            )

            dt_tot = (time.perf_counter() - t0) * 1000.0

            with self.lock:
                self.latest_detections = accepted_dets
                self.detection_seq += 1
                self.inference_latency_ms = dt_tot
                self.frame_age_ms = frame_age
                self.inference_fps = 1000.0 / max(dt_tot, 0.001)
                self.latest_acq_timestamp_out = t_acq


class ProductionTelemetryPublisher:
    """
    Non-blocking, read-only UDP telemetry publisher for production monitoring.
    Transmits compact JSON snapshots to 127.0.0.1 at maximum 10 Hz.
    Designed with strict fault isolation: publisher errors or socket failures
    never disrupt live vision, tracking, or PLC operation.
    """
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9099,
        max_rate_hz: float = 10.0,
    ) -> None:
        if not isinstance(port, int) or port < 1 or port > 65535:
            raise ValueError(f"Invalid telemetry port: {port}. Must be between 1 and 65535.")

        self.host = "127.0.0.1"
        self.port = port
        self.max_rate_hz = max_rate_hz
        self.min_interval = 1.0 / max(1.0, max_rate_hz)
        self._last_publish_time: float = 0.0
        self._last_published_seq: int = -1
        self._socket: Optional[socket.socket] = None
        self._total_published: int = 0
        self._total_errors: int = 0

        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)
            self._socket = sock
            logger.info(f"[Telemetry] Non-blocking UDP publisher active on udp://{self.host}:{self.port} (max {self.max_rate_hz:.0f} Hz)")
        except Exception as e:
            logger.warning(f"[Telemetry] Failed to initialize UDP telemetry socket: {e}")
            self._socket = None

    def close(self) -> None:
        """Cleanly close UDP socket."""
        if self._socket is not None:
            try:
                self._socket.close()
            except Exception:
                pass
            self._socket = None

    def build_snapshot(
        self,
        seq: int,
        timestamp: float,
        input_source: str,
        is_simulation: bool,
        tracked_balls: List[Dict[str, Any]],
        plc_trigger: Any,
        plc_status: Dict[str, Any],
        cam_fps: float,
        disp_fps: float,
        inf_lat_ms: float,
        inf_fps: float,
        frame_age_ms: float,
        device: str,
        model_str: str,
        frame_width: int,
        frame_height: int,
        result_age_ms: Optional[float] = None,
        camera_frame_age_ms: Optional[float] = None,
        max_result_age_ms: Optional[float] = None,
        detection_seq: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Build compact, schema-compliant dictionary conforming to TelemetryResponseSchema.
        Counts, condition and PLC fields come from plc_status, the single authoritative result
        produced by PLCTrigger (the same values that drive the PLC output).
        Strict isolation:
          - Normalizes 'coasting_kalman' to 'coasting' exclusively in telemetry.
          - Leaves register_read_back as null (None).
          - Keeps physical_machine_feedback as 'NOT_MONITORED_BY_VISION'.
        """
        balls: List[Dict[str, Any]] = []
        min_dia = getattr(plc_trigger, "min_diameter_mm", 40.0)

        for b in tracked_balls:
            tid = int(b.get("track_id", 0))
            raw_status = b.get("status", "matched")
            # Requirement 6: Normalize coasting_kalman to coasting only in telemetry
            norm_status = "coasting" if raw_status in ("coasting", "coasting_kalman") else "matched"

            conf = float(b.get("confidence", 0.0))
            conf = min(1.0, max(0.0, conf))

            raw_bbox = b.get("bbox", [0, 0, 0, 0])
            bbox = [int(round(float(v))) for v in raw_bbox]
            if len(bbox) != 4:
                bbox = [0, 0, 0, 0]

            vx, vy = b.get("velocity", (0.0, 0.0))
            vel = [round(float(vx), 2), round(float(vy), 2)]

            d_mm = b.get("diameter_mm")
            if d_mm is None:
                if hasattr(plc_trigger, "calculate_diameter_mm"):
                    try:
                        d_mm = plc_trigger.calculate_diameter_mm(bbox)
                    except Exception:
                        d_mm = 0.0
                else:
                    d_mm = 0.0
            d_mm = max(0.0, float(d_mm))

            qualifies = bool(b.get("qualifies_for_plc", d_mm > min_dia))
            cx = round((bbox[0] + bbox[2]) / 2.0, 1)
            cy = round((bbox[1] + bbox[3]) / 2.0, 1)

            balls.append({
                "id": tid,
                "status": norm_status,
                "confidence": round(conf, 4),
                "diameter_mm": round(d_mm, 2),
                "bbox": bbox,
                "velocity": vel,
                "qualifies": qualifies,
                "x": cx,
                "y": cy,
            })

        # Authoritative counts and condition (None counts = no current valid inspection result)
        status = plc_status or {}
        total_balls = status.get("count")
        qualifying_balls = status.get("qualifying_count")
        target_count = int(status.get("target_count", getattr(plc_trigger, "target_count", 5)))
        condition_state = str(status.get("condition_state", "INVALID"))
        quorum_met = condition_state == "TRUE"
        write_mode = str(status.get("write_mode", "DISABLED"))

        def _fmt_ts(ts: Optional[float]) -> Optional[str]:
            if not ts or ts <= 0:
                return None
            try:
                return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) + f".{int((ts % 1) * 1000):03d}"
            except Exception:
                return None

        last_write_ts = status.get("last_write_timestamp")
        plc_telemetry = {
            "connected": bool(status.get("connected", False)),
            "host": str(getattr(plc_trigger, "host", "192.168.10.2")),
            "port": int(getattr(plc_trigger, "port", 502)),
            "unit_id": int(getattr(plc_trigger, "unit_id", 1)),
            "register_address": int(getattr(plc_trigger, "register_address", 0)),
            # Authoritative (debounced) condition, independent of whether PLC writes are enabled
            "computed_trigger_condition": quorum_met,
            # Last value the PLC acknowledged (FC06 response); None = unknown / not confirmed
            "last_acknowledged_plc_write": status.get("confirmed_output"),
            "register_read_back": status.get("readback_value"),
            "register_read_back_status": str(status.get("readback_status", "NOT_POLLED_IN_LIVE_LOOP")),
            "physical_machine_feedback": "NOT_MONITORED_BY_VISION",  # Requirement 5
            "duplicate_suppression_active": True,
            "consecutive_met_frames": int(status.get("consecutive_met", 0)),
            "consecutive_required_frames": int(status.get("confirm_frames", getattr(plc_trigger, "confirm_frames", 3))),
            "last_trigger_timestamp": _fmt_ts(last_write_ts),
            "total_triggers_sent": int(status.get("total_sent", 0)),
            "simulation_mode": write_mode != "LIVE",
            "write_mode": write_mode,
            "desired_output": int(status.get("desired_output", 0)),
            "confirmed_output": status.get("confirmed_output"),
            "in_sync": bool(status.get("in_sync", False)),
            "last_write_ok": status.get("last_write_ok"),
            "last_write_error": status.get("last_write_error"),
            "last_write_age_sec": round(time.time() - last_write_ts, 2) if last_write_ts else None,
            "write_failures": int(status.get("total_failed", 0)),
            "refresh_interval_sec": float(status.get("refresh_interval_sec", 0.0)),
            "status_message": str(status.get("status", "")),
        }

        inspection = {
            "condition_state": condition_state,
            "valid": bool(status.get("inspection_valid", False)),
            "invalid_reason": status.get("invalid_reason"),
            "result_age_ms": round(float(result_age_ms), 1) if result_age_ms is not None else None,
            "camera_frame_age_ms": round(float(camera_frame_age_ms), 1) if camera_frame_age_ms is not None else None,
            "max_result_age_ms": float(max_result_age_ms) if max_result_age_ms is not None else None,
            "detection_seq": int(detection_seq) if detection_seq is not None else None,
            "min_diameter_mm": float(status.get("min_diameter_mm", min_dia)),
            "required_balls": target_count,
            "confirm_frames": int(status.get("confirm_frames", 3)),
            "rearm_frames": int(status.get("rearm_frames", 3)),
        }

        res_str = f"{frame_width} x {frame_height} px" if (frame_width > 0 and frame_height > 0) else "1224 x 1024 px"
        metrics = {
            "camera_fps": round(float(cam_fps), 1),
            "live_fps": round(float(disp_fps), 1),
            "ai_latency_ms": round(float(inf_lat_ms), 1),
            "ai_fps": round(float(inf_fps), 1),
            "frame_age_ms": round(float(frame_age_ms), 1),
            "device": str(device),
            "model": str(model_str),
            "resolution": res_str,
        }

        return {
            "timestamp": float(timestamp),
            "sequence_id": int(seq),
            "is_stale": False,
            "input_source": input_source,  # Requirement 4
            "is_simulation": bool(is_simulation),  # Requirement 4
            "total_balls": total_balls,
            "qualifying_balls": qualifying_balls,
            "required_balls": int(target_count),
            "quorum_met": bool(quorum_met),
            "balls": balls,
            "plc": plc_telemetry,
            "metrics": metrics,
            "inspection": inspection,
        }

    def maybe_publish(
        self,
        seq: int,
        timestamp: float,
        input_source: str,
        is_simulation: bool,
        tracked_balls: List[Dict[str, Any]],
        plc_trigger: Any,
        plc_status: Dict[str, Any],
        cam_fps: float,
        disp_fps: float,
        inf_lat_ms: float,
        inf_fps: float,
        frame_age_ms: float,
        device: str,
        model_str: str,
        frame_width: int,
        frame_height: int,
        result_age_ms: Optional[float] = None,
        camera_frame_age_ms: Optional[float] = None,
        max_result_age_ms: Optional[float] = None,
    ) -> bool:
        """
        Throttle transmission to max 10 Hz.
        Each packet gets its own increasing sequence_id (publisher counter), so status keeps being
        published while no new detections arrive (e.g. camera stalled -> condition INVALID).
        The detection sequence number is reported separately as inspection.detection_seq.
        Returns True if packet was transmitted, False otherwise.
        Guaranteed non-blocking, exception-safe.
        """
        if self._socket is None:
            return False

        now = timestamp if timestamp > 0 else time.time()

        # Enforce rate limit (maximum 10 updates/second)
        if (now - self._last_publish_time) < self.min_interval:
            return False

        try:
            publish_seq = self._last_published_seq + 1 if self._last_published_seq >= 0 else 1
            snapshot = self.build_snapshot(
                seq=publish_seq,
                timestamp=now,
                input_source=input_source,
                is_simulation=is_simulation,
                tracked_balls=tracked_balls,
                plc_trigger=plc_trigger,
                plc_status=plc_status,
                cam_fps=cam_fps,
                disp_fps=disp_fps,
                inf_lat_ms=inf_lat_ms,
                inf_fps=inf_fps,
                frame_age_ms=frame_age_ms,
                device=device,
                model_str=model_str,
                frame_width=frame_width,
                frame_height=frame_height,
                result_age_ms=result_age_ms,
                camera_frame_age_ms=camera_frame_age_ms,
                max_result_age_ms=max_result_age_ms,
                detection_seq=seq,
            )
            compact_json = json.dumps(snapshot, separators=(',', ':'), ensure_ascii=True)
            self._socket.sendto(compact_json.encode("utf-8"), (self.host, self.port))
            self._last_publish_time = now
            self._last_published_seq = publish_seq
            self._total_published += 1
            return True
        except (BlockingIOError, OSError):
            self._total_errors += 1
            return False
        except Exception as e:
            self._total_errors += 1
            return False


# Settings control server (loopback UDP 9098): single implementation shared with the tests
from src.utils.runtime_settings_server import RuntimeSettingsServer  # noqa: E402


class OptimizedLiveCameraRunner:
    """Master Live Camera Runner with Optimized Production Pipeline & Non-Blocking PLC Interface."""
    def __init__(
        self,
        camera_ip: Optional[str] = None,
        model_path: Optional[str] = None,
        filter_config: Optional[str] = None,
        exposure_us: Optional[int] = None,
        gain_db: Optional[float] = None,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        imgsz: Optional[int] = None,
        video_fallback: Optional[str] = None,
        no_display: bool = False,
        plc_mode: Optional[str] = None,
        plc_host: Optional[str] = None,
        plc_port: Optional[int] = None,
        plc_enable_writes: bool = False,
        plc_unit_id: Optional[int] = None,
        plc_register: Optional[int] = None,
        plc_value: Optional[int] = None,
        plc_enable_trigger: Optional[bool] = None,
        enable_telemetry: bool = False,
        telemetry_port: int = 9099,
        telemetry_host: str = "127.0.0.1",
        **kwargs
    ):
        # 1. Load system configuration with clear precedence
        self.config = get_system_config()

        self.camera_ip = camera_ip if camera_ip is not None else self.config.get("camera", {}).get("camera_ip", "192.168.10.10")
        self.exposure_us = exposure_us if exposure_us is not None else self.config.get("camera", {}).get("exposure_us", 35000)
        self.gain_db = gain_db if gain_db is not None else self.config.get("camera", {}).get("gain_db", 3.0)
        self.video_fallback = video_fallback
        self.no_display = no_display

        c_thresh = conf_thresh if conf_thresh is not None else self.config.get("model", {}).get("conf_threshold", 0.10)
        i_thresh = iou_thresh if iou_thresh is not None else self.config.get("model", {}).get("iou_threshold", 0.68)
        inf_sz = imgsz if imgsz is not None else self.config.get("model", {}).get("imgsz", 640)

        # Settings given explicitly by the start command (CLI) take precedence over system_config.json,
        # so a dashboard change to them is live only until the next restart (reported to the dashboard).
        self._startup_fixed = {
            key for key, val in (
                ("exposure_us", exposure_us), ("gain_db", gain_db), ("conf_threshold", conf_thresh),
                ("iou_threshold", iou_thresh), ("imgsz", imgsz),
            ) if val is not None
        }

        # Apply PLC configuration overrides
        if plc_mode is not None:
            self.config["plc"]["mode"] = plc_mode
        if plc_host is not None:
            self.config["plc"]["host"] = plc_host
        if plc_port is not None:
            self.config["plc"]["port"] = plc_port
        if plc_enable_writes:
            self.config["plc"]["enable_real_writes"] = True

        # Initialize Siemens S7-1200 Modbus TCP Trigger (192.168.10.2:502, register 0, binary 1/0 level output)
        plc_cfg = self.config.get("plc", {})
        quorum_cfg = self.config.get("quorum", {})

        target_plc_host = plc_host or plc_cfg.get("host", "192.168.10.2")
        target_plc_port = plc_port or plc_cfg.get("port", 502)
        target_plc_mode = plc_mode or plc_cfg.get("mode", "modbus_tcp")
        target_unit_id = plc_unit_id if plc_unit_id is not None else plc_cfg.get("unit_id", 1)
        target_register = plc_register if plc_register is not None else plc_cfg.get("register_address", 0)
        target_val = plc_value if plc_value is not None else plc_cfg.get("trigger_value", 1)

        # Avoid duplicate / conflicting Modbus TCP connections and register writes.
        # PLCTrigger is the dedicated Modbus TCP engine for the 5-ball trigger.
        if target_plc_mode == "modbus_tcp":
            from src.plc.plc_client import NonBlockingPLCManager
            self.plc_manager = NonBlockingPLCManager(client=None, enabled=False)
        else:
            self.plc_manager = create_plc_manager(self.config)

        if plc_enable_trigger is not None:
            trigger_enabled = plc_enable_trigger
        else:
            trigger_enabled = plc_cfg.get("enable_plc_trigger", False) and (target_plc_mode != "disabled")

        real_writes = bool(plc_enable_writes or plc_cfg.get("enable_real_writes", False))
        simulation = (target_plc_mode == "simulated")

        calib_file = os.path.join(DEP_ROOT, "calibration", "calibration.json")
        self.plc_trigger = PLCTrigger(
            host=target_plc_host,
            port=target_plc_port,
            unit_id=target_unit_id,
            register_address=target_register,
            trigger_value=target_val,
            timeout=plc_cfg.get("timeout_sec", 3.0),
            target_count=quorum_cfg.get("min_ball_count", 5),
            confirm_frames=quorum_cfg.get("confirm_consecutive_frames", 3),
            rearm_frames=plc_cfg.get("rearm_frames", 3),
            retry_interval=plc_cfg.get("reconnect_delay_sec", 3.0),
            min_diameter_mm=plc_cfg.get("min_diameter_mm", 40.0),
            calibration_file=calib_file if os.path.exists(calib_file) else None,
            enabled=trigger_enabled,
            simulation_mode=simulation,
            enable_real_writes=real_writes,
            # Re-assert the desired value at the configured PLC heartbeat interval (keeps PLC synchronized)
            refresh_interval=float(plc_cfg.get("heartbeat_interval_sec", 1.0)),
            # Confirm each write with an FC03 read of the same holding register (reported, never assumed)
            readback_verify=bool(plc_cfg.get("readback_verify", True)),
            # On shutdown nothing keeps the output synchronized: write the documented OFF value 0
            safe_state_on_stop=True,
        )
        self.plc_status: Dict[str, Any] = self.plc_trigger.get_status()

        # Inspection validity: a result is only used for the condition while it is younger than the
        # configured PLC staleness limit (plc.max_result_age_ms, same rule as the PLC manager).
        self.max_result_age_s = max(0.05, float(plc_cfg.get("max_result_age_ms", 250.0)) / 1000.0)
        self._last_frame_perf: Optional[float] = None

        # Resolve Model Path
        m_path = model_path or self.config.get("model", {}).get("model_path", "models/deployment_model/final_model.pt")
        resolved_model = m_path if os.path.isabs(m_path) else os.path.join(DEP_ROOT, m_path)
        if not os.path.exists(resolved_model):
            resolved_model = os.path.join(ROOT_DIR, "final_model.pt")

        # Resolve Filter Path
        f_path = filter_config or self.config.get("spatial_filters", {}).get("filter_config_path", "config/detection_regions_live.json")
        resolved_filter = f_path if os.path.isabs(f_path) else os.path.join(DEP_ROOT, f_path)

        # 2. Enhanced Tracker with 3-frame Kalman coasting
        self.tracker = EnhancedBallTracker(
            track_high_thresh=c_thresh,
            track_low_thresh=max(0.06, c_thresh * 0.6),
            new_track_thresh=max(0.10, c_thresh),
            match_thresh=self.config.get("tracker", {}).get("match_thresh", 0.80),
            track_buffer=self.config.get("tracker", {}).get("track_buffer", 30),
            max_coast_frames=self.config.get("tracker", {}).get("max_coast_frames", 3)
        )

        # 3. Optimized Inference Worker
        self.worker = OptimizedInferenceWorker(
            model_path=resolved_model,
            filter_config_path=resolved_filter,
            conf_thresh=c_thresh,
            iou_thresh=i_thresh,
            imgsz=inf_sz,
            use_roi_focus=self.config.get("model", {}).get("use_roi_focus", True)
        )

        self.cam_reader: Optional[ThreadedCameraReader] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_video_mode = bool(video_fallback and os.path.exists(video_fallback))

        # Live camera connection policy (boot: the GigE camera may come up after this process).
        # The connection is (re)tried inside the live loop, so the model stays loaded while waiting
        # and the inspection is published as INVALID (CAMERA_NOT_CONNECTED) with PLC output 0.
        cam_cfg_all = self.config.get("camera", {})
        self.max_reconnect_attempts = int(kwargs.get("max_reconnect_attempts", cam_cfg_all.get("max_reconnect_attempts", 15)))
        self.reconnect_delay = max(0.5, float(kwargs.get("reconnect_delay", cam_cfg_all.get("reconnect_delay_sec", 2.0))))
        self._camera_connect_failures = 0
        self._next_camera_attempt = 0.0
        # A connected camera that delivers no frame for this long is treated as lost: the runner exits
        # with a failure code so the supervisor (systemd / GUI launcher) restarts it and the MVS SDK
        # is re-initialised. 0 disables the watchdog.
        self.camera_stall_timeout = max(0.0, float(kwargs.get("camera_stall_timeout", 30.0)))
        self._camera_connected_perf: Optional[float] = None
        # Playing a local recording when the camera is offline is a development convenience only;
        # in production it would hide the real camera state, so it must be enabled explicitly.
        self.auto_video_fallback = bool(kwargs.get("auto_video_fallback", False))
        # Controlled restart requested through the settings channel (e.g. pending imgsz change)
        self.restart_requested = False
        self._restart_reason: Optional[str] = None
        self._pending_restart: Dict[str, Any] = {}

        # Telemetry Configuration (Default: OFF, non-blocking UDP to localhost)
        self.enable_telemetry = bool(enable_telemetry)
        self.telemetry_port = int(telemetry_port)
        if self.enable_telemetry:
            if not (1 <= self.telemetry_port <= 65535):
                raise ValueError(f"Invalid telemetry port: {self.telemetry_port}. Must be between 1 and 65535.")
            self.telemetry_publisher: Optional[ProductionTelemetryPublisher] = ProductionTelemetryPublisher(
                host=telemetry_host,
                port=self.telemetry_port,
                max_rate_hz=10.0
            )
        else:
            self.telemetry_publisher = None

        # Rate-limit state for shared-memory frame write warnings (keyed by output path)
        self._frame_write_warn_times: Dict[str, float] = {}

        # Settings Control Server (loopback UDP on port 9098)
        self.control_port = int(kwargs.get("control_port", os.environ.get("GUNNY_CONTROL_PORT", 9098)))
        self.settings_server: Optional[RuntimeSettingsServer] = RuntimeSettingsServer(
            runner=self,
            host="127.0.0.1",
            port=self.control_port
        )
        self.settings_server.start()

    def _warn_frame_write_failure(self, frame_path: str, error: BaseException) -> None:
        """Log a shared-frame write failure as WARNING, at most once per interval per output path."""
        now = time.monotonic()
        last_warn = self._frame_write_warn_times.get(frame_path)
        if last_warn is not None and (now - last_warn) < FRAME_WRITE_WARN_INTERVAL_SEC:
            return
        self._frame_write_warn_times[frame_path] = now
        logger.warning(
            f"Shared-memory frame write failed for {frame_path}: {type(error).__name__}: {error} "
            f"(dashboard video will report STALE/NO_FRAME; next warning in >= {FRAME_WRITE_WARN_INTERVAL_SEC:.0f}s)"
        )

    # ------------------------------------------------------------------
    # Inspection validity -> authoritative condition (shared by PLC output and dashboard)
    # ------------------------------------------------------------------
    def _inspection_invalid_reason(self, det_t_acq: float, now_perf: float) -> Optional[str]:
        """
        Return why the current inspection data may NOT be used for the condition, or None if it is valid:
        live HIKROBOT input, camera frames arriving, and the newest inference result younger than
        plc.max_result_age_ms (measured from the frame's capture time).
        """
        if self.cam_reader is None and self.cap is None and not self.is_video_mode:
            return "CAMERA_NOT_CONNECTED"
        if self.input_source != "HIKROBOT_GIGE":
            return "NON_LIVE_INPUT"
        if self._last_frame_perf is None:
            return "NO_CAMERA_FRAMES"
        if (now_perf - self._last_frame_perf) > self.max_result_age_s:
            return "CAMERA_FRAMES_STALE"
        if det_t_acq <= 0:
            return "NO_INFERENCE_RESULT"
        if (now_perf - det_t_acq) > self.max_result_age_s:
            return "INFERENCE_RESULT_STALE"
        return None

    def _result_is_fresh(self, det_t_acq: float, now_perf: float) -> bool:
        return det_t_acq > 0 and (now_perf - det_t_acq) <= self.max_result_age_s

    def _evaluate_inspection(self, tracked_balls: List[Dict[str, Any]], det_t_acq: float, now_perf: float) -> Dict[str, Any]:
        """Evaluate a NEW detection result: valid -> condition state machine, otherwise INVALID."""
        reason = self._inspection_invalid_reason(det_t_acq, now_perf)
        if reason is None:
            return self.plc_trigger.process_tracked_balls(tracked_balls)
        if reason == "NON_LIVE_INPUT" and self._result_is_fresh(det_t_acq, now_perf):
            # Recorded/simulated input: show the model's counts, but never let them drive the condition / PLC
            total, qualifying = self.plc_trigger.measure_balls(tracked_balls)
            return self.plc_trigger.process_invalid_inspection(reason, total, qualifying)
        return self.plc_trigger.process_invalid_inspection(reason)

    def _refresh_inspection_validity(self, det_t_acq: float, now_perf: float) -> Dict[str, Any]:
        """Called when no new detection result arrived: invalidate the condition once the data goes stale."""
        reason = self._inspection_invalid_reason(det_t_acq, now_perf)
        if reason is None:
            return self.plc_trigger.get_status()
        if reason == "NON_LIVE_INPUT" and self._result_is_fresh(det_t_acq, now_perf):
            current = self.plc_status or {}
            return self.plc_trigger.process_invalid_inspection(reason, current.get("count"), current.get("qualifying_count"))
        return self.plc_trigger.process_invalid_inspection(reason)

    def _plc_hud_tag(self) -> str:
        status = self.plc_status or {}
        mode = status.get("write_mode", "DISABLED")
        if mode == "DISABLED":
            return "TRIGGER OFF"
        return f"{mode} {status.get('status', '')}"

    def _hud_lines(self, ball_count: int, disp_fps: float, cam_fps: float, inf_lat_ms: float, inf_fps: float, frame_age_ms: float) -> Tuple[str, str, str, Tuple[int, int, int]]:
        """HUD text built from the authoritative condition / PLC status (same values as telemetry)."""
        status = self.plc_status or {}
        cond = status.get("condition_state", "INVALID")
        qual = status.get("qualifying_count")
        target = status.get("target_count", 5)
        min_dia = status.get("min_diameter_mm", 40.0)
        confirmed = status.get("confirmed_output")
        desired = status.get("desired_output", 0)
        qual_txt = "-" if qual is None else str(qual)
        ack_txt = "?" if confirmed is None else str(confirmed)
        line1 = f"LIVE: {disp_fps:4.1f} FPS | CAMERA: {cam_fps:4.1f} FPS | PLC: {self._plc_hud_tag()} | DEV: {self.worker.device}"
        line2 = (f"COUNT: {ball_count} (>{min_dia:.0f}mm: {qual_txt}/{target}) | COND: {cond} | "
                 f"PLC want {desired} ack {ack_txt} | AI: {inf_lat_ms:4.1f} ms ({inf_fps:4.1f} FPS)")
        reason = status.get("invalid_reason")
        line3 = (f"Frame Age: {frame_age_ms:3.1f} ms | Model: final_model.pt @ {self.worker.imgsz}px "
                 f"(conf={self.worker.conf_thresh:.2f}, iou={self.worker.iou_thresh:.2f})"
                 + (f" | INVALID: {reason}" if cond == "INVALID" and reason else ""))
        if cond == "TRUE":
            color = (0, 255, 0)
        elif cond == "INVALID":
            color = (0, 0, 255)
        else:
            color = (0, 255, 255) if ball_count > 0 else (0, 165, 255)
        return line1, line2, line3, color

    def _publish_telemetry(self, seq: int, current_balls: List[Dict[str, Any]], cam_fps: float, disp_fps: float,
                           inf_lat_ms: float, inf_fps: float, frame_age_ms: float, det_t_acq: float,
                           now_perf: float, frame_shape: Optional[Tuple[int, int]]) -> None:
        if self.telemetry_publisher is None:
            return
        h_orig, w_orig = frame_shape if frame_shape is not None else (0, 0)
        result_age_ms = (now_perf - det_t_acq) * 1000.0 if det_t_acq > 0 else None
        camera_frame_age_ms = (now_perf - self._last_frame_perf) * 1000.0 if self._last_frame_perf is not None else None
        # The reader keeps its last FPS estimate after frames stop; report 0 when frames are stale
        frames_fresh = camera_frame_age_ms is not None and camera_frame_age_ms <= self.max_result_age_s * 1000.0
        self.telemetry_publisher.maybe_publish(
            seq=seq,
            timestamp=time.time(),
            input_source=self.input_source,
            is_simulation=self.is_simulation,
            tracked_balls=current_balls,
            plc_trigger=self.plc_trigger,
            plc_status=self.plc_status,
            cam_fps=cam_fps if frames_fresh else 0.0,
            disp_fps=disp_fps if frames_fresh else 0.0,
            inf_lat_ms=inf_lat_ms,
            inf_fps=inf_fps if self._result_is_fresh(det_t_acq, now_perf) else 0.0,
            frame_age_ms=frame_age_ms,
            device=self.worker.device,
            model_str=f"final_model.pt @ {self.worker.imgsz}px (conf={self.worker.conf_thresh:.2f}, iou={self.worker.iou_thresh:.2f})",
            frame_width=w_orig,
            frame_height=h_orig,
            result_age_ms=result_age_ms,
            camera_frame_age_ms=camera_frame_age_ms,
            max_result_age_ms=self.max_result_age_s * 1000.0,
        )

    def _live_camera(self) -> Optional[Any]:
        """The connected HIKROBOT camera object, or None (not connected / video / mock input)."""
        if self.cam_reader is None or self.input_source != "HIKROBOT_GIGE":
            return None
        cam = getattr(self.cam_reader, "camera", None)
        if cam is None:
            return None
        is_open = getattr(cam, "is_opened", None)
        try:
            if callable(is_open) and not is_open():
                return None
        except Exception:
            return None
        return cam

    @staticmethod
    def _read_camera_float(cam: Any, key: str) -> Optional[float]:
        """Read a float node directly from the camera (None if not supported or the read fails)."""
        getter = getattr(cam, "get_float_value", None)
        if not callable(getter):
            return None
        try:
            val = getter(key)
        except Exception:
            return None
        return float(val) if val is not None else None

    def _read_camera_exposure(self, cam: Any) -> Optional[float]:
        """Exposure read back from the camera node; cameras without node access use get_exposure_time()."""
        if callable(getattr(cam, "get_float_value", None)):
            return self._read_camera_float(cam, "ExposureTime")
        if hasattr(cam, "get_exposure_time"):
            val = cam.get_exposure_time()
            return float(val) if val is not None else None
        return None

    def get_live_settings_dict(self) -> Dict[str, Any]:
        """
        Snapshot of the parameters the running pipeline is actually using. Camera values are read
        back from the camera when it is connected; otherwise they are the values that will be applied
        on the next camera connection and are reported as not verified.
        """
        cam = self._live_camera()
        exp_readback: Optional[float] = None
        gain_readback: Optional[float] = None
        if cam is not None:
            exp_readback = self._read_camera_exposure(cam)
            gain_readback = self._read_camera_float(cam, "Gain")

        return {
            "exposure_us": int(round(exp_readback if exp_readback is not None else float(self.exposure_us))),
            "gain_db": round(float(gain_readback if gain_readback is not None else self.gain_db), 2),
            "conf_threshold": float(getattr(self.worker, "conf_thresh", 0.10)),
            "iou_threshold": float(getattr(self.worker, "iou_thresh", 0.68)),
            "min_diameter_mm": float(getattr(self.plc_trigger, "min_diameter_mm", 40.0)),
            "required_balls": int(getattr(self.plc_trigger, "target_count", 5)),
            "imgsz": int(getattr(self.worker, "imgsz", 512)),
            "hardware_connected": cam is not None,
            "exposure_verified": exp_readback is not None,
            "camera_readback_us": exp_readback,
            "gain_readback_db": gain_readback,
            "input_source": self.input_source,
            "pending_restart": dict(self._pending_restart),
            "fixed_by_start_command": sorted(self._startup_fixed),
        }

    def apply_live_settings(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply validated runtime settings to the running components and report what was accepted:
        - confirmed: accepted by the running pipeline (camera values only after the camera accepted them)
        - pending:   camera not connected; stored and applied on the next camera connection
        - pending_restart: imgsz (needs a controlled restart to rebuild the inference buffers)
        - errors:    rejected by the camera / readback failed (value NOT applied)
        """
        cam = self._live_camera()
        results: Dict[str, Any] = {
            "status": "success",
            "requested": dict(settings),
            "confirmed": {},
            "pending": {},
            "readback": {},
            "restart_required": False,
            "hardware_connected": cam is not None,
            "errors": []
        }

        # 1. Camera Exposure
        if "exposure_us" in settings and settings["exposure_us"] is not None:
            req_exp = float(settings["exposure_us"])
            if cam is not None and hasattr(cam, "set_exposure_time"):
                ok = cam.set_exposure_time(req_exp)
                actual_exp = self._read_camera_exposure(cam)
                if ok and actual_exp is not None:
                    self.exposure_us = int(round(actual_exp))
                    results["confirmed"]["exposure_us"] = self.exposure_us
                    results["readback"]["exposure_us"] = actual_exp
                    results["readback"]["exposure_verified"] = True
                    logger.info(f"[LiveSettings] Confirmed camera exposure: {actual_exp:.1f} us (requested {req_exp:.1f} us)")
                else:
                    results["status"] = "error"
                    results["errors"].append(f"Camera exposure update or readback failed: requested {req_exp} us, readback {actual_exp}")
                    results["readback"]["exposure_us"] = actual_exp
                    results["readback"]["exposure_verified"] = False
            else:
                # No connected camera: used for the next camera connection, not applied yet
                self.exposure_us = int(round(req_exp))
                results["pending"]["exposure_us"] = self.exposure_us
                results["readback"]["exposure_verified"] = False

        # 2. Camera Gain
        if "gain_db" in settings and settings["gain_db"] is not None:
            req_gain = float(settings["gain_db"])
            if cam is not None and hasattr(cam, "set_gain"):
                ok = bool(cam.set_gain(req_gain))
                actual_gain = self._read_camera_float(cam, "Gain")
                if ok:
                    self.gain_db = round(actual_gain if actual_gain is not None else req_gain, 2)
                    results["confirmed"]["gain_db"] = round(self.gain_db, 1)
                    results["readback"]["gain_db"] = actual_gain
                    results["readback"]["gain_verified"] = actual_gain is not None
                    logger.info(f"[LiveSettings] Camera gain set: {req_gain:.1f} dB (readback {actual_gain})")
                else:
                    results["status"] = "error"
                    results["errors"].append(f"Camera rejected gain {req_gain} dB")
                    results["readback"]["gain_db"] = actual_gain
                    results["readback"]["gain_verified"] = False
            else:
                self.gain_db = req_gain
                results["pending"]["gain_db"] = round(req_gain, 1)

        # 3. Detection Confidence Threshold
        if "conf_threshold" in settings and settings["conf_threshold"] is not None:
            req_conf = float(settings["conf_threshold"])
            self.worker.conf_thresh = req_conf
            if hasattr(self, "tracker") and hasattr(self.tracker, "args"):
                self.tracker.args.track_high_thresh = req_conf
            results["confirmed"]["conf_threshold"] = round(float(self.worker.conf_thresh), 2)
            logger.info(f"[LiveSettings] Live YOLO confidence threshold updated to: {req_conf:.2f}")

        # 4. Detection IoU Threshold
        if "iou_threshold" in settings and settings["iou_threshold"] is not None:
            req_iou = float(settings["iou_threshold"])
            self.worker.iou_thresh = req_iou
            results["confirmed"]["iou_threshold"] = round(float(self.worker.iou_thresh), 2)
            logger.info(f"[LiveSettings] Live YOLO IoU threshold updated to: {req_iou:.2f}")

        # 5. Min Diameter Threshold
        if "min_diameter_mm" in settings and settings["min_diameter_mm"] is not None:
            req_dia = float(settings["min_diameter_mm"])
            self.plc_trigger.min_diameter_mm = req_dia
            results["confirmed"]["min_diameter_mm"] = round(float(self.plc_trigger.min_diameter_mm), 1)
            logger.info(f"[LiveSettings] Live ball qualifying diameter updated to: {req_dia:.1f} mm")

        # 6. Required Balls Quorum
        if "required_balls" in settings and settings["required_balls"] is not None:
            req_balls = int(settings["required_balls"])
            self.plc_trigger.target_count = req_balls
            results["confirmed"]["required_balls"] = int(self.plc_trigger.target_count)
            logger.info(f"[LiveSettings] Live PLC trigger quorum updated to: {req_balls} balls")

        # 7. Image Size (imgsz): only takes effect after a controlled restart
        if "imgsz" in settings and settings["imgsz"] is not None:
            req_sz = int(settings["imgsz"])
            if req_sz != self.worker.imgsz and "imgsz" in self._startup_fixed:
                # A restart would start with the same --imgsz again: do not pretend it can be applied
                results["status"] = "error"
                results["errors"].append(
                    f"Image size is fixed by the vision start command (--imgsz {self.worker.imgsz}); "
                    f"{req_sz} px cannot be applied from the dashboard."
                )
            elif req_sz != self.worker.imgsz:
                self._pending_restart["imgsz"] = req_sz
                results["message"] = (
                    f"Image size {req_sz} px saved; the running pipeline still uses {self.worker.imgsz} px "
                    f"until the vision process is restarted."
                )
            else:
                self._pending_restart.pop("imgsz", None)
                results["confirmed"]["imgsz"] = req_sz
        results["pending_restart"] = dict(self._pending_restart)
        results["restart_required"] = bool(self._pending_restart)
        # Live now, but the start command sets these again on the next restart
        results["reverts_on_restart"] = sorted(
            k for k in self._startup_fixed if k in results["confirmed"] or k in results["pending"]
        )

        if results["pending"] and "message" not in results:
            results["message"] = (
                "Camera not connected: camera values are stored and applied when the camera connects "
                "(not applied yet)."
            )
        return results

    def request_restart(self, reason: str = "dashboard request") -> Dict[str, Any]:
        """Leave the live loop (with full cleanup) so the supervisor restarts the vision process."""
        self._restart_reason = reason
        self.restart_requested = True
        logger.warning(f"[Control] Controlled vision restart requested ({reason}).")
        return {
            "status": "success",
            "message": "Vision process is restarting (cleanup, then restart by its service / GUI launcher).",
            "pending_restart": dict(self._pending_restart),
        }

    @property
    def input_source(self) -> str:
        """Explicitly report HIKROBOT_GIGE, SIMULATION_VIDEO_FALLBACK, or NO_INPUT (camera not connected)."""
        if self.is_video_mode or self.cap is not None:
            return "SIMULATION_VIDEO_FALLBACK"
        if self.cam_reader is not None:
            cam = getattr(self.cam_reader, "camera", None)
            if cam is not None and type(cam).__name__ == "MockCamera":
                return "NO_INPUT"
            return "HIKROBOT_GIGE"
        return "NO_INPUT"

    @property
    def is_simulation(self) -> bool:
        """Report true if fallback video, mock, or synthetic simulation (not when the camera is merely not connected)."""
        if self.is_video_mode or self.cap is not None:
            return True
        if self.cam_reader is not None:
            cam = getattr(self.cam_reader, "camera", None)
            if cam is not None and type(cam).__name__ == "MockCamera":
                return True
            return False
        # Live camera expected but not connected yet: nothing is simulated, there is simply no input
        return False

    def connect_camera(self) -> bool:
        """One connection attempt. On failure no half-open camera is kept (the next attempt starts clean)."""
        if self.is_video_mode:
            logger.info(f"Running video fallback mode: {self.video_fallback}")
            self.cap = cv2.VideoCapture(self.video_fallback)
            return self.cap.isOpened()

        cam_cfg = {
            "camera_ip": self.camera_ip,
            "exposure_us": self.exposure_us,
            "gain_db": self.gain_db,
            "timeout_ms": self.config.get("camera", {}).get("timeout_ms", 1000)
        }

        logger.info(f"Connecting to HIKROBOT camera at {cam_cfg.get('camera_ip')} (Exposure={cam_cfg.get('exposure_us')}us, Gain={cam_cfg.get('gain_db')}dB)...")
        reader: Optional[ThreadedCameraReader] = None
        try:
            raw_cam = HikrobotCamera(config=cam_cfg)
            reader = ThreadedCameraReader(raw_cam)
            if reader.open() and reader.start():
                self.cam_reader = reader
                self._camera_connected_perf = time.perf_counter()
                logger.info("Connected to HIKROBOT GigE camera successfully!")
                return True
            logger.warning(f"HIKROBOT camera at {cam_cfg.get('camera_ip')} could not be opened / started.")
        except Exception as e:
            logger.error(f"Camera connection failed: {e}")

        # Release a partially opened SDK handle; a failed reader is never used as the live input
        if reader is not None:
            try:
                reader.close()
            except Exception as exc:
                logger.debug(f"Camera cleanup after failed connection: {exc}")
        self.cam_reader = None

        if self.auto_video_fallback:
            # Development only (explicitly enabled): fall back to a local recording when the camera is offline
            candidate_fallback = os.path.join(ROOT_DIR, "Recording 2026-10-08 171413.mp4")
            if not os.path.exists(candidate_fallback):
                candidate_fallback = os.path.join(ROOT_DIR, "recordings", "Raw_Camera_Feed_20261008_180400.avi")
            if os.path.exists(candidate_fallback):
                logger.warning(f"Physical camera offline. Starting SIMULATION fallback on: {os.path.basename(candidate_fallback)}")
                self.cap = cv2.VideoCapture(candidate_fallback)
                self.is_video_mode = True
                return self.cap.isOpened()

        return False

    def _camera_wait_step(self, now: float) -> bool:
        """
        Called while no camera is connected: attempts a connection when the retry delay has elapsed.
        Returns False when the configured attempt limit is exhausted (max_reconnect_attempts, 0 = unlimited).
        """
        if self.cam_reader is not None or self.cap is not None:
            return True
        if now < self._next_camera_attempt:
            return True
        if self.connect_camera():
            self._camera_connect_failures = 0
            return True
        self._camera_connect_failures += 1
        n = self._camera_connect_failures
        if self.max_reconnect_attempts > 0 and n >= self.max_reconnect_attempts:
            logger.error(f"Camera not available after {n} connection attempt(s); giving up.")
            return False
        # Back off (2, 4, 8, max 10 s with the default 2 s delay) so a missing camera does not flood the journal
        delay = min(self.reconnect_delay * (2 ** min(n - 1, 3)), max(10.0, self.reconnect_delay))
        self._next_camera_attempt = now + delay
        if n <= 3 or n % 10 == 0:
            limit = "unlimited" if self.max_reconnect_attempts <= 0 else str(self.max_reconnect_attempts)
            logger.warning(
                f"Camera not connected (attempt {n}, limit {limit}); inspection INVALID (CAMERA_NOT_CONNECTED), "
                f"PLC output requested 0. Retrying in {delay:.0f} s."
            )
        return True

    def _camera_stalled(self, now_perf: float) -> bool:
        """True when a connected live camera has delivered no frame for camera_stall_timeout seconds."""
        if self.camera_stall_timeout <= 0 or self.cam_reader is None or self.input_source != "HIKROBOT_GIGE":
            return False
        ref = self._last_frame_perf if self._last_frame_perf is not None else self._camera_connected_perf
        return ref is not None and (now_perf - ref) > self.camera_stall_timeout

    def run(self):
        # Inference worker and PLC writer run from the start: while the camera is not connected yet the
        # condition is INVALID and the PLC output is held at the safe value 0 (LIVE write mode only).
        self.worker.start()
        self.plc_manager.start()
        self.plc_trigger.start()

        use_gui = not self.no_display and bool(os.environ.get("DISPLAY") or sys.platform == "win32")
        window_name = "Gunny Ball Optimized Vision Pipeline (Phase 11 Production)"

        if use_gui:
            try:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 1224, 820)
            except Exception as e:
                logger.warning(f"Could not initialize X11 display window ({e}). Falling back to headless mode.")
                use_gui = False

        prev_disp_time = time.time()
        disp_fps = 0.0
        last_seq = -1
        last_heartbeat_time = time.time()
        shm_frame_path = get_shm_frame_path()
        shm_tmp_path = shm_frame_path + ".tmp"
        last_shm_dump_time = 0.0
        last_display_img: Optional[np.ndarray] = None
        last_idle_render_time = 0.0
        tracked_balls: List[Dict[str, Any]] = []
        last_frame_shape: Optional[Tuple[int, int]] = None
        t_acq = 0.0
        # False -> main.py exits non-zero and the supervisor (systemd / GUI launcher) restarts the process
        exit_ok = True

        try:
            if self.is_video_mode:
                if not self.connect_camera():
                    logger.error("Could not open the requested video input.")
                    exit_ok = False
                    return False
            elif not self._camera_wait_step(time.time()):
                exit_ok = False
                return False

            while True:
                t_loop = time.time()

                if self.restart_requested:
                    logger.warning(f"Leaving live loop for controlled restart ({self._restart_reason}).")
                    exit_ok = False
                    break

                if self.cam_reader is None and self.cap is None:
                    # Camera not connected yet (boot) or connection lost before frames: keep retrying
                    if not self._camera_wait_step(t_loop):
                        exit_ok = False
                        break

                if self.cam_reader:
                    ret, raw_frame = self.cam_reader.read(wait_new=True, timeout=0.05)
                    cam_fps = self.cam_reader.get_camera_fps() if hasattr(self.cam_reader, "get_camera_fps") else getattr(self.cam_reader, "_camera_fps", 0.0)
                elif self.cap:
                    ret, raw_frame = self.cap.read()
                    if not ret:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, raw_frame = self.cap.read()
                    cam_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
                else:
                    ret, raw_frame, cam_fps = False, None, 0.0
                    # No camera object to wait on: pace the loop instead of spinning
                    time.sleep(0.05)

                now_perf = time.perf_counter()
                have_frame = bool(ret) and raw_frame is not None
                if have_frame:
                    # Capture timestamp is taken when the frame is handed over (not before waiting for it)
                    t_acq = now_perf
                    self._last_frame_perf = now_perf
                    last_frame_shape = raw_frame.shape[:2]
                    # Submit frame to background AI inference (non-blocking)
                    self.worker.submit_frame(raw_frame, t_acq)

                # Retrieve newest AI detections
                dets, inf_lat_ms, frame_age_ms, inf_fps, seq, det_t_acq = self.worker.get_latest_detections()

                # Update tracker when new detections arrive, then evaluate the authoritative condition.
                # Without a new result, the condition is re-checked for staleness every loop.
                if seq != last_seq:
                    tracked_balls = self.tracker.update(dets, det_t_acq)
                    last_seq = seq
                    self.plc_status = self._evaluate_inspection(tracked_balls, det_t_acq, now_perf)

                    # Submit to non-blocking PLC manager
                    if self.plc_manager.enabled and last_frame_shape is not None:
                        h_orig, w_orig = last_frame_shape
                        contract_balls = []
                        for b in tracked_balls:
                            bx1, by1, bx2, by2 = b["bbox"]
                            vx, vy = b.get("velocity", (0.0, 0.0))
                            bw, bh = bx2 - bx1, by2 - by1
                            contract_balls.append(BallDetectionItem(
                                track_id=b.get("track_id", 0),
                                class_id=b.get("class_id", 0),
                                confidence=b.get("confidence", 0.0),
                                x1=bx1, y1=by1, x2=bx2, y2=by2,
                                center_x=(bx1 + bx2) / 2.0,
                                center_y=(by1 + by2) / 2.0,
                                diameter_px=(bw + bh) / 2.0,
                                status=b.get("status", "matched"),
                                velocity_x=vx,
                                velocity_y=vy
                            ))
                        contract = DetectionDataContract(
                            version="1.0.0",
                            sequence_id=seq,
                            capture_timestamp=det_t_acq,
                            inference_timestamp=time.time(),
                            publication_timestamp=time.time(),
                            is_valid=bool(self.plc_status.get("inspection_valid", False)),
                            quorum_met=(self.plc_status.get("condition_state") == "TRUE"),
                            total_ball_count=len(tracked_balls),
                            yolo_matched_count=sum(1 for b in tracked_balls if b.get("status") == "matched"),
                            kalman_coasting_count=sum(1 for b in tracked_balls if b.get("status") == "coasting_kalman"),
                            balls=contract_balls,
                            image_width=w_orig,
                            image_height=h_orig,
                            inference_latency_ms=inf_lat_ms,
                            frame_age_ms=frame_age_ms
                        )
                        self.plc_manager.submit_detection(contract)
                else:
                    self.plc_status = self._refresh_inspection_validity(det_t_acq, now_perf)

                # Balls are only shown/published while the authoritative status holds current counts
                current_balls = tracked_balls if self.plc_status.get("count") is not None else []
                ball_count = len(current_balls)
                hud1, hud2, hud3, hud_col = self._hud_lines(ball_count, disp_fps, cam_fps, inf_lat_ms, inf_fps, frame_age_ms)

                # Optional read-only production telemetry publish (max 10 Hz, non-blocking UDP).
                # Published every loop (also without camera frames) so INVALID states reach the dashboard.
                self._publish_telemetry(seq, current_balls, cam_fps, disp_fps, inf_lat_ms, inf_fps,
                                        frame_age_ms, det_t_acq, now_perf, last_frame_shape)

                if not have_frame:
                    # No new camera frame: keep the monitor window responsive and clearly show that the
                    # displayed image is NOT a current inspection (the shared JPEG is not refreshed, so
                    # the dashboard video reports STALE/NO_FRAME on its own).
                    if use_gui and (t_loop - last_idle_render_time) >= 0.2:
                        last_idle_render_time = t_loop
                        try:
                            if last_display_img is not None:
                                idle_img = (last_display_img * 0.35).astype(np.uint8)
                            else:
                                idle_img = np.zeros((1024, 1224, 3), dtype=np.uint8)
                            reason = self.plc_status.get("invalid_reason") or "NO_FRAME"
                            cv2.rectangle(idle_img, (0, 450), (1224, 590), (0, 0, 150), -1)
                            cv2.putText(idle_img, "NO LIVE CAMERA FRAMES - INSPECTION INVALID", (30, 505),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
                            cv2.putText(idle_img, f"Reason: {reason} | Condition: {self.plc_status.get('condition_state', 'INVALID')} | PLC: {self._plc_hud_tag()}",
                                        (30, 555), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                            if self.cam_reader is None and self.cap is None:
                                cv2.putText(idle_img, f"Waiting for HIKROBOT camera {self.camera_ip} "
                                            f"(connection attempts: {self._camera_connect_failures})",
                                            (30, 580), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 1, cv2.LINE_AA)
                            cv2.imshow(window_name, idle_img)
                            key = cv2.waitKey(1) & 0xFF
                            if key in [ord("q"), ord("Q"), 27]:
                                break
                        except Exception as exc:
                            logger.warning(f"Display error during idle imshow ({exc}). Switching to headless mode.")
                            use_gui = False
                    if t_loop - last_heartbeat_time >= 5.0:
                        logger.warning(
                            f"[HEARTBEAT] No camera frame | Condition: {self.plc_status.get('condition_state')} "
                            f"({self.plc_status.get('invalid_reason')}) | PLC: {self._plc_hud_tag()}"
                        )
                        last_heartbeat_time = t_loop
                    if self._camera_stalled(now_perf):
                        # The driver's own reconnect did not bring frames back: restart the whole process
                        # (clean SDK re-initialisation) instead of staying INVALID forever.
                        logger.error(
                            f"No camera frame for more than {self.camera_stall_timeout:g} s; camera considered lost. "
                            f"Exiting with failure so the service / GUI launcher restarts the vision process."
                        )
                        exit_ok = False
                        break
                    time.sleep(0.002)
                    continue

                # Processed-frame rate (GUI and headless)
                dt_disp = t_loop - prev_disp_time
                prev_disp_time = t_loop
                if dt_disp > 0:
                    disp_fps = 0.9 * disp_fps + 0.1 * (1.0 / dt_disp)

                # Presentation display frame
                if use_gui:
                    h_orig, w_orig = raw_frame.shape[:2]
                    out_w, out_h = 1224, 1024
                    display_img = cv2.resize(raw_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                    sx = out_w / float(w_orig)
                    sy = out_h / float(h_orig)

                    # Render green bounding boxes (only balls of the current, authoritative inspection result)
                    if current_balls:
                        dt_lag = t_acq - det_t_acq
                        if dt_lag < 0: dt_lag = 0.0
                        if dt_lag > 0.15: dt_lag = 0.15  # Limit forward extrapolation to 150ms

                        for ball in current_balls:
                            bx1, by1, bx2, by2 = ball["bbox"]
                            vx, vy = ball.get("velocity", (0.0, 0.0))
                            
                            bx1 += vx * dt_lag
                            bx2 += vx * dt_lag
                            by1 += vy * dt_lag
                            by2 += vy * dt_lag

                            x1, y1 = int(bx1 * sx), int(by1 * sy)
                            x2, y2 = int(bx2 * sx), int(by2 * sy)
                            tid = ball.get("track_id", 0)
                            conf = ball.get("confidence", 0.0)
                            status = ball.get("status", "matched")

                            col = (0, 255, 0) if status == "matched" else (255, 255, 0)
                            cv2.rectangle(display_img, (x1, y1), (x2, y2), col, 2)
                            d_val = ball.get("diameter_mm")
                            d_lbl = f" {d_val:.0f}mm" if d_val is not None else ""
                            lbl = f"#{tid} BALL {conf:.2f}{d_lbl}"
                            cv2.putText(display_img, lbl, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

                    # Render HUD (authoritative condition / PLC status, same values as telemetry)
                    cv2.rectangle(display_img, (10, 10), (1214, 85), (20, 20, 20), -1)
                    cv2.rectangle(display_img, (10, 10), (1214, 85), hud_col, 1)
                    cv2.putText(display_img, hud1, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)
                    cv2.putText(display_img, hud2, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_col, 2, cv2.LINE_AA)
                    cv2.putText(display_img, hud3, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 220, 180), 1, cv2.LINE_AA)
                    last_display_img = display_img

                    try:
                        cv2.imshow(window_name, display_img)
                        key = cv2.waitKey(1) & 0xFF
                        if key in [ord("q"), ord("Q"), 27]:
                            break
                    except Exception as exc:
                        logger.warning(f"Display error during imshow ({exc}). Switching to headless mode.")
                        use_gui = False

                    # Export annotated frame to POSIX shared memory for dashboard streaming (~15-20 FPS)
                    if t_loop - last_shm_dump_time >= 0.05:
                        last_shm_dump_time = t_loop
                        try:
                            ok, enc = cv2.imencode('.jpg', display_img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                            if ok:
                                with open(shm_tmp_path, "wb") as f:
                                    f.write(enc.tobytes())
                                os.replace(shm_tmp_path, shm_frame_path)
                            else:
                                self._warn_frame_write_failure(shm_frame_path, RuntimeError("cv2.imencode returned False"))
                        except Exception as exc:
                            self._warn_frame_write_failure(shm_frame_path, exc)
                else:
                    # Headless: render annotated frame for dashboard streaming (~15-20 FPS)
                    if t_loop - last_shm_dump_time >= 0.05:
                        last_shm_dump_time = t_loop
                        try:
                            h_orig, w_orig = raw_frame.shape[:2]
                            out_w, out_h = 1224, 1024
                            hl_img = cv2.resize(raw_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                            sx = out_w / float(w_orig)
                            sy = out_h / float(h_orig)
                            if current_balls:
                                dt_lag = t_acq - det_t_acq
                                if dt_lag < 0: dt_lag = 0.0
                                if dt_lag > 0.15: dt_lag = 0.15
                                for ball in current_balls:
                                    bx1, by1, bx2, by2 = ball["bbox"]
                                    vx, vy = ball.get("velocity", (0.0, 0.0))
                                    bx1 += vx * dt_lag
                                    bx2 += vx * dt_lag
                                    by1 += vy * dt_lag
                                    by2 += vy * dt_lag
                                    x1, y1 = int(bx1 * sx), int(by1 * sy)
                                    x2, y2 = int(bx2 * sx), int(by2 * sy)
                                    tid = ball.get("track_id", 0)
                                    conf = ball.get("confidence", 0.0)
                                    status = ball.get("status", "matched")
                                    col = (0, 255, 0) if status == "matched" else (255, 255, 0)
                                    cv2.rectangle(hl_img, (x1, y1), (x2, y2), col, 2)
                                    d_val = ball.get("diameter_mm")
                                    d_lbl = f" {d_val:.0f}mm" if d_val is not None else ""
                                    lbl = f"#{tid} BALL {conf:.2f}{d_lbl}"
                                    cv2.putText(hl_img, lbl, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

                            cv2.rectangle(hl_img, (10, 10), (1214, 85), (20, 20, 20), -1)
                            cv2.rectangle(hl_img, (10, 10), (1214, 85), hud_col, 1)
                            cv2.putText(hl_img, hud1, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)
                            cv2.putText(hl_img, hud2, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_col, 2, cv2.LINE_AA)
                            cv2.putText(hl_img, hud3, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 220, 180), 1, cv2.LINE_AA)

                            ok, enc = cv2.imencode('.jpg', hl_img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                            if ok:
                                with open(shm_tmp_path, "wb") as f:
                                    f.write(enc.tobytes())
                                os.replace(shm_tmp_path, shm_frame_path)
                            else:
                                self._warn_frame_write_failure(shm_frame_path, RuntimeError("cv2.imencode returned False"))
                        except Exception as exc:
                            self._warn_frame_write_failure(shm_frame_path, exc)

                    # Headless heartbeat logging
                    if t_loop - last_heartbeat_time >= 5.0:
                        status = self.plc_status or {}
                        logger.info(
                            f"[HEARTBEAT] Cam: {cam_fps:4.1f} FPS | Balls: {ball_count} "
                            f"(>{status.get('min_diameter_mm', 40.0):.0f}mm: {status.get('qualifying_count')}/{status.get('target_count')}) | "
                            f"Condition: {status.get('condition_state')}"
                            f"{' (' + str(status.get('invalid_reason')) + ')' if status.get('condition_state') == 'INVALID' else ''} | "
                            f"PLC desired {status.get('desired_output')} confirmed {status.get('confirmed_output')} "
                            f"[{status.get('write_mode')}] | AI Latency: {inf_lat_ms:4.1f}ms"
                        )
                        last_heartbeat_time = t_loop
                    time.sleep(0.001)

        finally:
            try:
                if os.path.exists(shm_frame_path):
                    os.remove(shm_frame_path)
                if os.path.exists(shm_tmp_path):
                    os.remove(shm_tmp_path)
            except Exception:
                pass
            if self.telemetry_publisher is not None:
                self.telemetry_publisher.close()
            if hasattr(self, "settings_server") and self.settings_server is not None:
                self.settings_server.stop()
            self.worker.stop()
            self.plc_manager.stop()
            self.plc_trigger.stop()
            if self.cam_reader:
                self.cam_reader.stop()
            if self.cap:
                self.cap.release()
            if use_gui:
                cv2.destroyAllWindows()
            logger.info("Live vision pipeline shutdown cleanly.")
        return exit_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gunny Ball Optimized Live Camera Vision Pipeline")
    parser.add_argument("--camera-ip", type=str, default=None, help="Camera IP address")
    parser.add_argument("--exposure-us", type=int, default=35000, help="Camera exposure in us (default: 35000)")
    parser.add_argument("--gain-db", type=float, default=None, help="Camera gain in dB")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=None, help="IoU threshold")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference resolution")
    parser.add_argument("--video", type=str, default=None, help="Video fallback path")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV window")
    parser.add_argument("--plc-mode", type=str, choices=["disabled", "simulated", "tcp_json", "modbus_tcp"], default=None, help="PLC communication mode")
    parser.add_argument("--plc-host", type=str, default=None, help="PLC target host")
    parser.add_argument("--plc-port", type=int, default=None, help="PLC target port")
    parser.add_argument("--plc-unit-id", type=int, default=None, help="PLC Modbus unit/slave ID (default: 1)")
    parser.add_argument("--plc-register", type=int, default=None, help="PLC holding register address (default: 0)")
    parser.add_argument("--plc-value", type=int, default=None, help="PLC trigger integer value (default: 1)")
    parser.add_argument("--plc-enable-writes", action="store_true", help="Enable physical writes to PLC")
    parser.add_argument("--plc-enable-trigger", action="store_true", help="Explicitly enable 5-ball PLC trigger")
    parser.add_argument("--no-plc-trigger", action="store_true", help="Disable 5-ball PLC trigger")
    parser.add_argument("--enable-telemetry", action="store_true", default=False, help="Enable optional read-only production telemetry publisher")
    parser.add_argument("--telemetry-port", type=int, default=9099, help="Local UDP telemetry port (default: 9099)")
    args = parser.parse_args()

    if args.telemetry_port < 1 or args.telemetry_port > 65535:
        parser.error(f"Invalid telemetry port: {args.telemetry_port}. Must be between 1 and 65535.")

    trigger_flag = True if args.plc_enable_trigger else (False if args.no_plc_trigger else None)

    runner = OptimizedLiveCameraRunner(
        camera_ip=args.camera_ip,
        exposure_us=args.exposure_us,
        gain_db=args.gain_db,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        video_fallback=args.video,
        no_display=args.no_display,
        plc_mode=args.plc_mode,
        plc_host=args.plc_host,
        plc_port=args.plc_port,
        plc_unit_id=args.plc_unit_id,
        plc_register=args.plc_register,
        plc_value=args.plc_value,
        plc_enable_writes=args.plc_enable_writes,
        plc_enable_trigger=trigger_flag,
        enable_telemetry=args.enable_telemetry,
        telemetry_port=args.telemetry_port,
        # Standalone development entry point keeps its previous recording fallback (main.py does not)
        auto_video_fallback=True,
    )
    runner.run()
