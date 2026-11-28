"""
Threaded Camera Reader for High-Frame-Rate GigE Vision Cameras.

Decouples physical camera frame acquisition (~23+ FPS) from slower
downstream processing (e.g. YOLO inference at ~2.6 FPS on CPU).

Features:
  - Dedicated background thread continuously acquires frames from hardware
  - Latest-frame strategy: Always provides the newest acquired frame to processing
  - Automatic frame dropping: Discards unconsumed older frames to prevent queue lag
  - Independent telemetry: Accurately reports Camera Acquisition FPS vs Processing FPS
"""

import time
import threading
import logging
from typing import Optional, Tuple, Dict, Any
import numpy as np

logger = logging.getLogger("GannyBall.CameraThread")


class ThreadedCameraReader:
    def __init__(self, camera: Any, fps_window_size: int = 30):
        """
        Wrap any CameraBackend to provide threaded, non-blocking latest-frame acquisition.

        Args:
            camera: CameraBackend instance (e.g. HikrobotCamera, GentlCamera)
            fps_window_size: Number of frames over which to compute sliding acquisition FPS
        """
        self.camera = camera
        self.fps_window_size = fps_window_size

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()

        # Shared frame state
        self._latest_frame: Optional[np.ndarray] = None
        self._new_frame_available = False

        # Metrics
        self.total_acquired = 0
        self.total_dropped = 0
        self.total_read_by_consumer = 0
        self._acq_timestamps = []
        self._camera_fps = 0.0

    def open(self) -> bool:
        if not self.camera.is_opened():
            return self.camera.open()
        return True

    def start(self) -> bool:
        if not self.camera.start():
            return False

        self._running = True
        self._new_frame_event.clear()
        self._thread = threading.Thread(target=self._acquisition_worker, daemon=True, name="CamAcqWorker")
        self._thread.start()
        logger.info("Threaded camera acquisition worker started.")
        return True

    def _acquisition_worker(self):
        """Continuous background loop pulling frames from camera hardware."""
        last_log_time = time.time()
        while self._running:
            ret, frame = self.camera.read()
            now = time.time()

            if ret and frame is not None:
                with self._lock:
                    self.total_acquired += 1
                    if self._new_frame_available:
                        # Previous frame was not read by consumer before new one arrived
                        self.total_dropped += 1

                    self._latest_frame = frame
                    self._new_frame_available = True

                    # Sliding window FPS calculation
                    self._acq_timestamps.append(now)
                    if len(self._acq_timestamps) > self.fps_window_size:
                        self._acq_timestamps.pop(0)

                    if len(self._acq_timestamps) >= 2:
                        dt = self._acq_timestamps[-1] - self._acq_timestamps[0]
                        if dt > 0:
                            self._camera_fps = (len(self._acq_timestamps) - 1) / dt

                self._new_frame_event.set()
            else:
                # Slight sleep on failure to prevent CPU spinning
                time.sleep(0.005)

            # Periodic heartbeat log every 10 seconds
            if now - last_log_time > 10.0:
                last_log_time = now
                logger.debug(
                    f"[Camera Acq Worker] Acquired: {self.total_acquired}, "
                    f"Dropped: {self.total_dropped}, Camera FPS: {self._camera_fps:.1f}"
                )

    def read_latest(self, only_new: bool = False) -> Tuple[bool, Optional[np.ndarray], Dict[str, Any]]:
        """
        Get the freshest frame acquired from camera.
        Zero-copy reference return to eliminate redundant 15 MB array allocations.
        
        Args:
            only_new: If True, only returns True if a brand new unread frame is available.
        Returns:
            (success, frame, telemetry_dict)
        """
        with self._lock:
            if only_new and not self._new_frame_available:
                frame = None
                success = False
            else:
                frame = self._latest_frame
                success = (frame is not None)
                if success:
                    self._new_frame_available = False
                    self.total_read_by_consumer += 1

            cam_fps = self._camera_fps
            acq_count = self.total_acquired
            drop_count = self.total_dropped
            consumed_count = self.total_read_by_consumer

        telemetry = {
            "camera_fps": cam_fps,
            "total_acquired": acq_count,
            "total_dropped": drop_count,
            "total_consumed": consumed_count,
        }

        if not success or frame is None:
            return False, None, telemetry

        # Zero-copy: physical frame is uniquely allocated per grab by CameraBackend
        return True, frame, telemetry

    def read(self, wait_new: bool = False, timeout: Optional[float] = None) -> Tuple[bool, Optional[np.ndarray]]:
        """
        CameraBackend compatibility shim.
        If wait_new is True, blocks until a fresh frame arrives (or timeout occurs),
        preventing spin loops and duplicate processing.
        """
        if wait_new:
            self._new_frame_event.wait(timeout=timeout)
            self._new_frame_event.clear()
            success, frame, _ = self.read_latest(only_new=True)
            return success, frame
        else:
            success, frame, _ = self.read_latest(only_new=False)
            return success, frame

    def get_camera_fps(self) -> float:
        with self._lock:
            return self._camera_fps

    def get_drop_count(self) -> int:
        with self._lock:
            return self.total_dropped

    def stop(self) -> bool:
        self._running = False
        self._new_frame_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        return self.camera.stop()

    def close(self):
        self.stop()
        self.camera.close()

    def is_opened(self) -> bool:
        return self.camera.is_opened()

    def set_exposure_time(self, exposure_us: float) -> bool:
        """Forward exposure update to underlying camera backend."""
        if hasattr(self.camera, "set_exposure_time"):
            return self.camera.set_exposure_time(exposure_us)
        return False

    def get_exposure_time(self) -> Optional[float]:
        """Query exposure from underlying camera backend."""
        if hasattr(self.camera, "get_exposure_time"):
            return self.camera.get_exposure_time()
        return None

    def set_frame_rate(self, fps: float) -> bool:
        """Forward frame rate configuration to underlying camera backend."""
        if hasattr(self.camera, "set_frame_rate"):
            return self.camera.set_frame_rate(fps)
        return False

    def get_frame_rate(self) -> Optional[float]:
        """Query camera hardware frame rate limit."""
        if hasattr(self.camera, "get_frame_rate"):
            return self.camera.get_frame_rate()
        return None

    def get_camera_settings(self) -> Dict[str, Any]:
        """Forward camera settings query to underlying camera backend."""
        if hasattr(self.camera, "get_camera_settings"):
            return self.camera.get_camera_settings()
        return {}
