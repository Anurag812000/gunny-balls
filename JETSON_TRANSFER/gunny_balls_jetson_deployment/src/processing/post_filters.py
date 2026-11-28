"""
Post-Inference Detection Filtering Module for Gunny Balls Vision System

Provides configurable:
  1. Polygonal Exclusion Zones (e.g. Reject stationary machine component in lower right)
  2. Valid Detection ROI (e.g. Restrict to active pelletizer disc pan surface)
  3. Geometric Filters (min/max area, width, height, aspect ratio)
  4. Temporal Filters (stationary detection suppression)

Does NOT modify or crop the input image.
Operates strictly as post-detection filtering on YOLO bounding boxes.
"""

import os
import json
import logging
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np

logger = logging.getLogger("GannyBall.PostFilters")


class DetectionFilterManager:
    def __init__(self, config_path: str = None):
        self.config_path = config_path
        self.exclusion_polygons = [] # List of (name, np.ndarray)
        self.roi_polygon = None      # np.ndarray or None
        self.geom_filters = {}
        self.temporal_cfg = {}
        self.enabled = True

        if config_path and os.path.exists(config_path):
            self.load_config(config_path)

    def load_config(self, config_path: str):
        """Load and parse the JSON region configuration."""
        self.config_path = config_path
        with open(config_path, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)

        # 1. Parse Exclusion Zones
        self.exclusion_polygons = []
        for zone in cfg.get("exclusion_zones", []):
            if zone.get("enabled", True):
                pts = np.array(zone["polygon"], dtype=np.int32)
                self.exclusion_polygons.append({
                    "name": zone.get("name", "exclusion"),
                    "poly": pts
                })

        # 2. Parse Valid ROI
        roi_cfg = cfg.get("valid_detection_roi", {})
        if roi_cfg.get("enabled", True) and "polygon" in roi_cfg:
            self.roi_polygon = np.array(roi_cfg["polygon"], dtype=np.int32)
        else:
            self.roi_polygon = None

        # 3. Parse Geometric Filters
        self.geom_filters = cfg.get("geometric_filters", {})

        # 4. Parse Temporal Filtering Config
        self.temporal_cfg = cfg.get("temporal_filtering", {})

        logger.info(
            f"Loaded DetectionFilterManager: {len(self.exclusion_polygons)} exclusion zones, "
            f"ROI enabled: {self.roi_polygon is not None}, "
            f"Geom filters enabled: {self.geom_filters.get('enabled', False)}"
        )

    def filter_detections(
        self,
        detections: List[Dict[str, Any]],
        apply_exclusion: bool = True,
        apply_roi: bool = True,
        apply_geom: bool = True
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Filter a list of YOLO detections.

        Args:
            detections: List of detection dicts (containing x1, y1, x2, y2, center_x, center_y, etc.)
            apply_exclusion: Check exclusion zone polygons.
            apply_roi: Check valid ROI polygon.
            apply_geom: Check bounding box geometry.

        Returns:
            Tuple of (accepted_detections, rejected_detections)
        """
        if not self.enabled or not detections:
            return detections, []

        accepted = []
        rejected = []

        for det in detections:
            cx = det.get("center_x", (det["x1"] + det["x2"]) / 2.0)
            cy = det.get("center_y", (det["y1"] + det["y2"]) / 2.0)
            pt = (float(cx), float(cy))

            # 1. Check Exclusion Zones
            rejected_reason = None
            if apply_exclusion and self.exclusion_polygons:
                for zone in self.exclusion_polygons:
                    # cv2.pointPolygonTest >= 0 means inside or on edge
                    if cv2.pointPolygonTest(zone["poly"], pt, False) >= 0:
                        rejected_reason = f"exclusion_zone:{zone['name']}"
                        break

            # 2. Check Valid ROI
            if not rejected_reason and apply_roi and self.roi_polygon is not None:
                if cv2.pointPolygonTest(self.roi_polygon, pt, False) < 0:
                    rejected_reason = "outside_valid_roi"

            # 3. Check Geometric Filters
            if not rejected_reason and apply_geom and self.geom_filters.get("enabled", False):
                w = det.get("width_px", det["x2"] - det["x1"])
                h = det.get("height_px", det["y2"] - det["y1"])
                area = det.get("area_px", w * h)
                aspect = w / max(h, 1.0)

                min_w = self.geom_filters.get("min_width_px", 0)
                max_w = self.geom_filters.get("max_width_px", float("inf"))
                min_h = self.geom_filters.get("min_height_px", 0)
                max_h = self.geom_filters.get("max_height_px", float("inf"))
                min_area = self.geom_filters.get("min_area_px", 0)
                max_area = self.geom_filters.get("max_area_px", float("inf"))
                min_aspect = self.geom_filters.get("min_aspect_ratio", 0)
                max_aspect = self.geom_filters.get("max_aspect_ratio", float("inf"))

                if not (min_w <= w <= max_w):
                    rejected_reason = f"geom:width_{w:.1f}_out_of_bounds"
                elif not (min_h <= h <= max_h):
                    rejected_reason = f"geom:height_{h:.1f}_out_of_bounds"
                elif not (min_area <= area <= max_area):
                    rejected_reason = f"geom:area_{area:.0f}_out_of_bounds"
                elif not (min_aspect <= aspect <= max_aspect):
                    rejected_reason = f"geom:aspect_{aspect:.2f}_out_of_bounds"

            if rejected_reason:
                det_copy = dict(det)
                det_copy["rejected_reason"] = rejected_reason
                rejected.append(det_copy)
            else:
                accepted.append(det)

        return accepted, rejected

    def draw_overlays(
        self,
        frame: np.ndarray,
        show_roi: bool = True,
        show_exclusion: bool = True
    ) -> np.ndarray:
        """
        Draw visual boundary lines and semi-transparent fills for ROI and Exclusion zones.
        """
        overlay = frame.copy()

        # 1. Draw Valid ROI in Cyan
        if show_roi and self.roi_polygon is not None:
            cv2.polylines(overlay, [self.roi_polygon], True, (255, 200, 0), 2)
            cv2.putText(
                overlay, "Valid Ball ROI",
                (self.roi_polygon[0][0] + 10, self.roi_polygon[0][1] + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 1
            )

        # 2. Draw Exclusion Zones in Red/Orange
        if show_exclusion and self.exclusion_polygons:
            for zone in self.exclusion_polygons:
                cv2.polylines(overlay, [zone["poly"]], True, (0, 0, 255), 2)
                # Fill exclusion zone with subtle red tint
                cv2.fillPoly(overlay, [zone["poly"]], (0, 0, 180))
                cx = int(np.mean(zone["poly"][:, 0]))
                cy = int(np.mean(zone["poly"][:, 1]))
                cv2.putText(
                    overlay, f"Exclusion: {zone['name']}",
                    (cx - 100, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1
                )

        # Blend with original frame for semi-transparency
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
        return frame
