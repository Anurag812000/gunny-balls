"""
Mock / Video Camera Backend for Ganny Ball Project.

Implements CameraBackend for offline testing, repeatable recorded-video validation,
and fallback without requiring physical GigE Vision hardware.
"""

import os
import logging
from typing import Tuple, Optional, Any
import numpy as np
import cv2
from .camera_interface import CameraBackend

logger = logging.getLogger("GannyBall.Camera.Mock")


class MockVideoCamera(CameraBackend):
    """
    OpenCV-based fallback camera adapter implementing the CameraBackend interface.
    Supports video file playback (with auto-loop for continuous validation)
    or standard webcam device indices.
    """

    def __init__(self, source: Any = "your_video.mp4", exposure_us: float = 35000.0):
        self.source = source
        self.exposure_us = float(exposure_us)
        self.cap: Optional[cv2.VideoCapture] = None
        self._is_opened = False
        self._is_grabbing = False

    def open(self) -> bool:
        src = self.source
        # Handle relative path resolution
        if isinstance(src, str) and not os.path.exists(src):
            # Check parent directory
            parent_candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", src)
            if os.path.exists(parent_candidate):
                src = os.path.abspath(parent_candidate)

        self.cap = cv2.VideoCapture(src)
        self._is_opened = self.cap.isOpened()
        if self._is_opened:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            logger.info(f"Mock/Video camera opened from source: '{self.source}' ({width}x{height} @ {fps:.1f} fps)")
        else:
            logger.error(f"Could not open video source: '{self.source}'")
        return self._is_opened

    def start(self) -> bool:
        if not self._is_opened:
            logger.error("Cannot start: camera is not open.")
            return False
        self._is_grabbing = True
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._is_opened or not self._is_grabbing or self.cap is None:
            return False, None

        ret, frame = self.cap.read()
        if not ret:
            # Auto-loop video file for continuous testing
            if isinstance(self.source, str):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()

        return ret, frame

    def stop(self) -> bool:
        self._is_grabbing = False
        return True

    def close(self) -> None:
        self.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._is_opened = False
        logger.info("Mock/Video camera closed.")

    def is_opened(self) -> bool:
        return self._is_opened

    def set_exposure_time(self, exposure_us: float) -> bool:
        """Set simulated exposure time in microseconds."""
        if exposure_us <= 0:
            return False
        self.exposure_us = float(exposure_us)
        return True

    def get_exposure_time(self) -> Optional[float]:
        """Query simulated exposure time in microseconds."""
        return getattr(self, "exposure_us", 35000.0)

    def set_gain(self, gain_db: float) -> bool:
        """Set simulated analog gain in decibels."""
        if gain_db < 0:
            return False
        self.gain_db = float(gain_db)
        return True

    def get_gain(self) -> float:
        """Query simulated analog gain in decibels."""
        return getattr(self, "gain_db", 3.0)

