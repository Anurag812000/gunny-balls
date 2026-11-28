"""
Camera Backend Interface for Ganny Ball Project.

Defines the unified, stable abstract base class for all camera backends:
  - GentlCamera:     Vendor-independent GenICam / GenTL acquisition via Harvesters
  - HikrobotCamera:  Native HIKROBOT MVS C-API acquisition
  - MockVideoCamera: Video file playback and synthetic camera simulation for testing
"""

from abc import ABC, abstractmethod
from typing import Tuple, Optional
import numpy as np


class CameraBackend(ABC):
    """
    Abstract Base Class defining the unified camera acquisition interface.
    Downstream processing (YOLO detector, calibration, PLC trigger) interacts
    exclusively with this interface and has no dependency on specific camera SDKs.
    """

    @abstractmethod
    def open(self) -> bool:
        """
        Discover and open the camera device, configure parameters,
        and prepare data buffers.
        Returns:
            bool: True if camera opened successfully, False otherwise.
        """
        pass

    @abstractmethod
    def start(self) -> bool:
        """
        Start image stream acquisition.
        Returns:
            bool: True if acquisition started, False otherwise.
        """
        pass

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Retrieve the latest frame from the camera stream and return it as
        an OpenCV-compatible BGR NumPy array (dtype=uint8, shape=(H, W, 3)).

        Returns:
            Tuple[bool, Optional[np.ndarray]]: (success, frame_bgr)
        """
        pass

    @abstractmethod
    def stop(self) -> bool:
        """
        Stop image stream acquisition without disconnecting the device.
        Returns:
            bool: True if stopped, False otherwise.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """
        Stop acquisition and release all camera, transport layer, and SDK resources.
        """
        pass

    @abstractmethod
    def is_opened(self) -> bool:
        """
        Check if the camera is currently open and communication is active.
        Returns:
            bool: True if open, False otherwise.
        """
        pass

    def set_exposure_time(self, exposure_us: float) -> bool:
        """
        Set camera exposure time in microseconds (us).
        Returns True if setting was applied and verified, False otherwise.
        """
        return False

    def get_exposure_time(self) -> Optional[float]:
        """
        Query current exposure time in microseconds (us) from camera hardware.
        Returns float exposure in microseconds or None if unsupported/unavailable.
        """
        return None

    # OpenCV cv2.VideoCapture compatibility aliases
    def release(self) -> None:
        """Alias for close() to match OpenCV VideoCapture."""
        self.close()

    def isOpened(self) -> bool:
        """Alias for is_opened() to match OpenCV VideoCapture."""
        return self.is_opened()
