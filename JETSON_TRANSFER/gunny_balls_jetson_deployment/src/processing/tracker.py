"""
Object Tracking Module for Gunny Balls Vision System.
Optimized for deployment on NVIDIA Jetson Nano with HIKROBOT camera frames.

Wraps native Ultralytics BYTETracker to provide:
  - Low-latency association of post-filtered YOLO detections.
  - Persistent, unique ball IDs (#1, #2, #3, ...).
  - Kalman-filtered bounding box trajectory smoothing.
  - Trajectory trail visualization.
"""

import os
import yaml
import logging
from types import SimpleNamespace
from collections import deque
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

logger = logging.getLogger("GannyBall.JetsonTracker")


class DetectionBatch:
    """
    Lightweight container compatible with Ultralytics BYTETracker.
    Provides .xyxy, .xywh, .conf, .cls attributes and supports boolean mask slicing.
    """
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)
        
        if len(self.xyxy) > 0:
            cx = (self.xyxy[:, 0] + self.xyxy[:, 2]) / 2.0
            cy = (self.xyxy[:, 1] + self.xyxy[:, 3]) / 2.0
            w = np.maximum(self.xyxy[:, 2] - self.xyxy[:, 0], 1.0)
            h = np.maximum(self.xyxy[:, 3] - self.xyxy[:, 1], 1.0)
            self.xywh = np.stack([cx, cy, w, h], axis=1)
        else:
            self.xywh = np.zeros((0, 4), dtype=np.float32)

    def __getitem__(self, mask):
        return DetectionBatch(self.xyxy[mask], self.conf[mask], self.cls[mask])

    def __len__(self):
        return len(self.xyxy)


class BallTracker:
    def __init__(self, config_path: Optional[str] = None, **kwargs):
        """
        Initialize the ByteTrack ball tracker.
        
        Args:
            config_path: Path to tracker_config.yaml (optional).
            kwargs: Direct parameter overrides.
        """
        self.config = {
            "tracker_type": "bytetrack",
            "track_high_thresh": 0.40,
            "track_low_thresh": 0.15,
            "new_track_thresh": 0.40,
            "track_buffer": 30,
            "match_thresh": 0.80,
            "fuse_score": True,
            "show_trails": True,
            "max_trail_len": 20,
            "trail_thickness": 2,
            "min_hits": 1,
            "frame_rate": 30
        }
        
        if config_path and os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if loaded and isinstance(loaded, dict):
                    self.config.update(loaded)
                    logger.info(f"Loaded tracker configuration from {config_path}")

        self.config.update(kwargs)

        self.args = SimpleNamespace(
            tracker_type=self.config.get("tracker_type", "bytetrack"),
            track_high_thresh=float(self.config.get("track_high_thresh", 0.40)),
            track_low_thresh=float(self.config.get("track_low_thresh", 0.15)),
            new_track_thresh=float(self.config.get("new_track_thresh", 0.40)),
            track_buffer=int(self.config.get("track_buffer", 30)),
            match_thresh=float(self.config.get("match_thresh", 0.80)),
            fuse_score=bool(self.config.get("fuse_score", True))
        )

        self.tracker = BYTETracker(self.args)
        self.max_trail_len = int(self.config.get("max_trail_len", 20))
        self.show_trails = bool(self.config.get("show_trails", True))

        self.trails: Dict[int, deque] = {}
        self.unique_track_ids = set()
        self.previous_active_ids = set()
        self.lost_track_ids = set()
        self.recovery_events_count = 0
        self.total_frames_processed = 0

    def update(self, filtered_detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update tracker with accepted detections from post-filters.
        """
        self.total_frames_processed += 1

        if filtered_detections:
            xyxy_list = []
            conf_list = []
            cls_list = []
            for det in filtered_detections:
                xyxy_list.append([det["x1"], det["y1"], det["x2"], det["y2"]])
                conf_list.append(det.get("confidence", 0.50))
                cls_list.append(det.get("class_id", 0))
            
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
        tracked_objects = []
        current_frame_track_ids = set()

        if len(raw_tracks) > 0:
            for track_data in raw_tracks:
                x1, y1, x2, y2 = [float(v) for v in track_data[:4]]
                track_id = int(track_data[4])
                conf = float(track_data[5])
                cls_id = int(track_data[6])

                current_frame_track_ids.add(track_id)
                self.unique_track_ids.add(track_id)

                cx = int((x1 + x2) / 2.0)
                cy = int((y1 + y2) / 2.0)

                is_recovered = (track_id in self.lost_track_ids)
                if is_recovered:
                    self.lost_track_ids.remove(track_id)
                    self.recovery_events_count += 1

                if track_id not in self.trails:
                    self.trails[track_id] = deque(maxlen=self.max_trail_len)
                self.trails[track_id].append((cx, cy))

                tracked_objects.append({
                    "track_id": track_id,
                    "bbox": [x1, y1, x2, y2],
                    "center": (cx, cy),
                    "confidence": conf,
                    "class_id": cls_id,
                    "width_px": x2 - x1,
                    "height_px": y2 - y1,
                    "trail": list(self.trails[track_id]),
                    "is_recovered": is_recovered
                })

        newly_lost = self.previous_active_ids - current_frame_track_ids
        for lid in newly_lost:
            self.lost_track_ids.add(lid)

        self.previous_active_ids = current_frame_track_ids

        active_and_lost = set(t.track_id for t in (self.tracker.tracked_stracks + self.tracker.lost_stracks))
        stale_trail_ids = [tid for tid in self.trails if tid not in active_and_lost]
        for tid in stale_trail_ids:
            del self.trails[tid]
            if tid in self.lost_track_ids:
                self.lost_track_ids.remove(tid)

        return tracked_objects

    def get_summary_stats(self) -> Dict[str, Any]:
        return {
            "total_frames_processed": self.total_frames_processed,
            "total_unique_tracks": len(self.unique_track_ids),
            "current_active_tracks": len(self.previous_active_ids),
            "current_lost_tracks_in_buffer": len(self.lost_track_ids),
            "total_recovery_events": self.recovery_events_count,
            "tracker_type": self.config.get("tracker_type", "bytetrack")
        }

    def reset(self):
        self.tracker.reset()
        self.trails.clear()
        self.unique_track_ids.clear()
        self.previous_active_ids.clear()
        self.lost_track_ids.clear()
        self.recovery_events_count = 0
        self.total_frames_processed = 0
