"""
Camera Calibration Module for Ganny Ball Project.

Supports:
  1. Simple scale calibration (px/mm ratio from a known distance) — temporary
  2. Full homography calibration (4+ point pairs) — future

Usage:
  # Simple scale calibration
  calib = CameraCalibrator()
  calib.set_scale(px_distance=120.0, mm_distance=65.0)
  world_x, world_y = calib.pixel_to_world(640, 480)

  # Save / Load
  calib.save("calibration.json")
  calib = CameraCalibrator.load("calibration.json")

Architecture note:
  The pixel_to_world() interface is stable.
  When full homography is implemented, the same function signature is used.
  Downstream code does NOT need to change.
"""

import json
import math
import os
import numpy as np
import cv2
from typing import Tuple, Optional


class CameraCalibrator:
    def __init__(self):
        self.calibration_type = None  # "scale" or "homography"
        self.px_per_mm = None         # For simple scale calibration
        self.homography_matrix = None  # For full homography (3x3 numpy array)
        self.reference_points = []     # List of (px_point, world_point) pairs
        self.notes = ""

    # ─────────────────────────────────────────
    # Simple Scale Calibration
    # ─────────────────────────────────────────

    def set_scale(self, px_distance: float, mm_distance: float):
        """
        Set a simple linear scale calibration from a known reference distance.

        WARNING: This assumes a flat, fronto-parallel surface with no perspective distortion.
        This is a TEMPORARY approximation. Replace with full homography for production use.

        Args:
            px_distance: The measured distance in pixels between two reference points.
            mm_distance: The known real-world distance in millimeters between the same two points.
        """
        if px_distance <= 0 or mm_distance <= 0:
            raise ValueError("Both px_distance and mm_distance must be positive")

        self.px_per_mm = px_distance / mm_distance
        self.calibration_type = "scale"
        print(f"  Scale calibration set: {self.px_per_mm:.4f} px/mm ({1/self.px_per_mm:.4f} mm/px)")

    def set_scale_from_points(self, p1_px: Tuple[float, float], p2_px: Tuple[float, float], mm_distance: float):
        """
        Convenience: set scale from two pixel points and a known real-world distance.
        """
        px_dist = math.hypot(p2_px[0] - p1_px[0], p2_px[1] - p1_px[1])
        self.reference_points = [(p1_px, None), (p2_px, None)]
        self.set_scale(px_dist, mm_distance)

    # ─────────────────────────────────────────
    # Full Homography Calibration (future)
    # ─────────────────────────────────────────

    def set_homography(self, pixel_points: list, world_points: list):
        """
        Compute a homography matrix from 4+ corresponding point pairs.

        Args:
            pixel_points: List of (x, y) pixel coordinates.
            world_points: List of (X, Y) world coordinates in mm.
        """
        if len(pixel_points) < 4 or len(world_points) < 4:
            raise ValueError("At least 4 point pairs are required for homography")

        src = np.array(pixel_points, dtype=np.float32)
        dst = np.array(world_points, dtype=np.float32)

        H, status = cv2.findHomography(src, dst)
        if H is None:
            raise RuntimeError("Homography computation failed")

        self.homography_matrix = H
        self.calibration_type = "homography"
        self.reference_points = list(zip(pixel_points, world_points))
        print(f"  Homography calibration set from {len(pixel_points)} point pairs.")

    # ─────────────────────────────────────────
    # Core Conversion
    # ─────────────────────────────────────────

    def pixel_to_world(self, px: float, py: float) -> Tuple[float, float]:
        """
        Convert pixel coordinates to world coordinates (mm).

        Returns:
            (world_x_mm, world_y_mm)
        """
        if self.calibration_type is None:
            raise RuntimeError("Camera is not calibrated. Call set_scale() or set_homography() first.")

        if self.calibration_type == "scale":
            # Simple linear conversion (assumes origin at image origin)
            world_x = px / self.px_per_mm
            world_y = py / self.px_per_mm
            return world_x, world_y

        elif self.calibration_type == "homography":
            # Full perspective transform
            pt = np.array([[[px, py]]], dtype=np.float32)
            result = cv2.perspectiveTransform(pt, self.homography_matrix)
            world_x = float(result[0, 0, 0])
            world_y = float(result[0, 0, 1])
            return world_x, world_y

        else:
            raise RuntimeError(f"Unknown calibration type: {self.calibration_type}")

    def pixel_distance_to_mm(self, px_distance: float) -> float:
        """
        Convert a pixel distance to mm using the current calibration.
        Only valid for scale calibration (linear assumption).
        """
        if self.calibration_type != "scale" or self.px_per_mm is None:
            raise RuntimeError("pixel_distance_to_mm only works with scale calibration")
        return px_distance / self.px_per_mm

    def is_calibrated(self) -> bool:
        return self.calibration_type is not None

    # ─────────────────────────────────────────
    # Save / Load
    # ─────────────────────────────────────────

    def save(self, path: str):
        data = {
            "calibration_type": self.calibration_type,
            "px_per_mm": self.px_per_mm,
            "homography_matrix": self.homography_matrix.tolist() if self.homography_matrix is not None else None,
            "notes": self.notes,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Calibration saved to: {path}")

    @classmethod
    def load(cls, path: str) -> "CameraCalibrator":
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        calib = cls()
        calib.calibration_type = data["calibration_type"]
        calib.px_per_mm = data["px_per_mm"]
        if data["homography_matrix"] is not None:
            calib.homography_matrix = np.array(data["homography_matrix"], dtype=np.float64)
        calib.notes = data.get("notes", "")
        return calib
