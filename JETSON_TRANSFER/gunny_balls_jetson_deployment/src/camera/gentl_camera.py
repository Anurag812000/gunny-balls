"""
GenICam / GenTL Camera Adapter for Ganny Ball Project.

Acquires frames from GenICam / GigE Vision industrial cameras (such as the
HIKROBOT MV-CS050-10GC) using the vendor-independent EMVA GenTL interface
via the Harvesters Python library.

Architecture:
  HIKROBOT MV-CS050-10GC -> GenTL Producer (.cti) -> Harvester -> OpenCV BGR Frame

Implements the unified CameraBackend interface:
  open()      -> bool
  start()     -> bool
  read()      -> (bool, np.ndarray)  [Returns OpenCV BGR format]
  stop()      -> bool
  close()     -> None
  is_opened() -> bool
"""

import os
import sys
import time
import logging
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import cv2

from .camera_interface import CameraBackend

logger = logging.getLogger("GannyBall.Camera.GenTL")


def find_gentl_producer(custom_path: Optional[str] = None) -> Optional[str]:
    """
    Locate a valid GenTL Producer (.cti file) across known vendor and standard paths.
    Prioritizes:
      1. User-specified custom_path from camera_config.json
      2. GENICAM_GENTL64_PATH environment variable
      3. HIKROBOT official GenTL Producer (MvProducerGEV.cti)
      4. Balluff / Matrix Vision GenTL Producer (mvGenTLProducer.cti)
      5. Linux / Jetson aarch64 standard paths
    """
    if custom_path and os.path.isfile(custom_path):
        return os.path.abspath(custom_path)

    # Check GENICAM_GENTL64_PATH environment variable
    env_gentl = os.environ.get("GENICAM_GENTL64_PATH", "")
    if env_gentl:
        for p in env_gentl.split(os.pathsep):
            if os.path.isfile(p) and p.lower().endswith(".cti"):
                return os.path.abspath(p)
            elif os.path.isdir(p):
                for f in os.listdir(p):
                    if f.lower().endswith(".cti"):
                        return os.path.abspath(os.path.join(p, f))

    # Known standard candidate locations
    candidates = [
        # HIKROBOT Windows x64 MVS GenTL Producer
        r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64\MvProducerGEV.cti",
        r"C:\Program Files\Common Files\MVS\Runtime\Win64_x64\MvProducerGEV.cti",
        r"C:\Program Files (x86)\MVS\Runtime\Win64_x64\MvProducerGEV.cti",
        r"C:\Program Files\MVS\Runtime\Win64_x64\MvProducerGEV.cti",
        # Matrix Vision / Balluff Windows x64 GenTL Producer
        r"C:\Program Files\Matrix Vision\mvIMPACT Acquire\bin\x64\mvGenTLProducer.cti",
        r"C:\Program Files\Balluff\mvIMPACT Acquire\bin\x64\mvGenTLProducer.cti",
        r"C:\Program Files (x86)\Balluff\mvIMPACT Acquire\bin\x64\mvGenTLProducer.cti",
        # HIKROBOT Linux / Jetson aarch64 GenTL Producer
        "/opt/MVS/lib/aarch64/MvProducerGEV.cti",
        "/opt/MVS/lib/64/MvProducerGEV.cti",
        # Matrix Vision / Balluff Linux / Jetson arm64 GenTL Producer
        "/opt/mvIMPACT_Acquire/lib/arm64/mvGenTLProducer.cti",
        "/opt/mvIMPACT_Acquire/lib/x86_64/mvGenTLProducer.cti",
        # Linux standard GenTL paths
        "/usr/lib/aarch64-linux-gnu/gentl/libaravis-gentl.so",
        "/usr/lib/x86_64-linux-gnu/gentl/libaravis-gentl.so",
    ]

    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)

    return None


class GentlCamera(CameraBackend):
    """
    Vendor-independent camera adapter utilizing GenICam GenTL and Harvesters.
    Works with any GenTL-compliant Producer (.cti), such as Hikrobot's MvProducerGEV.cti
    or Matrix Vision's mvGenTLProducer.cti.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        serial_number: Optional[str] = None,
        camera_ip: Optional[str] = None,
        cti_path: Optional[str] = None,
        timeout_ms: int = 1000,
        exposure_us: Optional[float] = None,
        gain: Optional[float] = None,
        packet_size: int = 1500,
        jumbo_frames: bool = False,
        reconnect: bool = True,
        max_reconnect_attempts: int = 3,
    ):
        cfg = config or {}
        self.serial_number = serial_number or cfg.get("serial_number") or ""
        self.camera_ip = camera_ip or cfg.get("camera_ip") or ""
        self.cti_path = cti_path or cfg.get("cti_path") or ""
        self.timeout_ms = int(cfg.get("timeout_ms") or timeout_ms)
        raw_exp = cfg.get("exposure_us") if cfg.get("exposure_us") is not None else exposure_us
        self.exposure_us = float(raw_exp) if raw_exp is not None else 35000.0
        self.gain = cfg.get("gain") if cfg.get("gain") is not None else gain
        self.packet_size = int(cfg.get("packet_size") or packet_size)
        self.jumbo_frames = bool(cfg.get("jumbo_frames", jumbo_frames))
        self.reconnect = bool(cfg.get("reconnect", reconnect))
        self.max_reconnect_attempts = int(cfg.get("max_reconnect_attempts", max_reconnect_attempts))

        # Runtime State
        self.harvester = None
        self.ia = None  # ImageAcquirer
        self.selected_cti: Optional[str] = None
        self._is_opened = False
        self._is_grabbing = False
        self.reconnect_count = 0
        self.device_info: Dict[str, str] = {}

    @classmethod
    def is_available(cls) -> bool:
        """Check if Harvesters and genicam libraries are installed."""
        try:
            from harvesters.core import Harvester  # noqa
            return True
        except ImportError:
            return False

    @classmethod
    def enumerate_devices(cls, cti_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Enumerate all connected GigE Vision / GenTL cameras through the GenTL Producer.
        Returns a list of device information dictionaries.
        """
        try:
            from harvesters.core import Harvester
        except ImportError:
            logger.error("The 'harvesters' Python package is not installed. Run: pip install harvesters")
            return []

        resolved_cti = find_gentl_producer(cti_path)
        if not resolved_cti:
            logger.error("No valid GenTL Producer (.cti file) found on system.")
            return []

        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            try:
                cti_dir = os.path.dirname(resolved_cti)
                os.add_dll_directory(cti_dir)
            except Exception:
                pass

        h = Harvester()
        try:
            h.add_file(resolved_cti)
            h.update()
            discovered = []
            for idx, dev in enumerate(h.device_info_list):
                dev_id = getattr(dev, "id_", "")
                serial = getattr(dev, "serial_number", "")
                vendor = getattr(dev, "vendor", "")
                model = getattr(dev, "model", "")
                user_name = getattr(dev, "user_defined_name", "")
                version = getattr(dev, "version", "")

                discovered.append({
                    "index": idx,
                    "vendor": vendor or "Unknown",
                    "model": model or "Unknown",
                    "serial": serial or "Unknown",
                    "id": dev_id or "Unknown",
                    "user_name": user_name,
                    "version": version,
                    "cti_path": resolved_cti,
                })
            return discovered
        except Exception as e:
            logger.error(f"Error during GenTL device enumeration: {e}")
            return []
        finally:
            h.reset()

    def open(self) -> bool:
        """
        Discover and open the GenTL camera using Harvesters.
        Configures exposure, gain, packet size, and loads GenICam node map.
        """
        if self._is_opened:
            return True

        try:
            from harvesters.core import Harvester
        except ImportError:
            logger.error(
                "Harvesters package is not installed.\n"
                "To install Harvester and GenICam: pip install harvesters genicam"
            )
            return False

        # Locate .cti GenTL producer
        self.selected_cti = find_gentl_producer(self.cti_path)
        if not self.selected_cti:
            logger.error(
                "\n[ERROR] No GenTL Producer (.cti file) found on the system!\n"
                "To use the GenTL backend with HIKROBOT MV-CS050-10GC:\n"
                "  1. HIKROBOT Official GenTL Producer:\n"
                "     - Windows: C:\\Program Files (x86)\\Common Files\\MVS\\Runtime\\Win64_x64\\MvProducerGEV.cti\n"
                "     - Jetson aarch64: /opt/MVS/lib/aarch64/MvProducerGEV.cti\n"
                "  2. Or generic Balluff/Matrix Vision GenTL Producer (mvGenTLProducer.cti)\n"
                "  3. Configure 'cti_path' in deployment/camera_config.json\n"
            )
            return False

        logger.info(f"Using GenTL Producer: {self.selected_cti}")

        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            try:
                cti_dir = os.path.dirname(self.selected_cti)
                os.add_dll_directory(cti_dir)
            except Exception:
                pass

        try:
            self.harvester = Harvester()
            self.harvester.add_file(self.selected_cti)
            self.harvester.update()

            if not self.harvester.device_info_list:
                logger.error(f"No cameras discovered by GenTL Producer: {self.selected_cti}")
                self.close()
                return False

            logger.info(f"Discovered {len(self.harvester.device_info_list)} GenTL device(s):")
            target_index = 0
            for idx, dev in enumerate(self.harvester.device_info_list):
                dev_id = getattr(dev, "id_", "")
                serial = getattr(dev, "serial_number", "")
                vendor = getattr(dev, "vendor", "")
                model = getattr(dev, "model", "")
                logger.info(f"  [{idx}] Vendor: {vendor} | Model: {model} | Serial: {serial} | ID: {dev_id}")

                # Match by serial or IP if requested
                if self.serial_number and self.serial_number.lower() in serial.lower():
                    target_index = idx
                elif self.camera_ip and self.camera_ip in dev_id:
                    target_index = idx

            selected_dev = self.harvester.device_info_list[target_index]
            self.device_info = {
                "vendor": getattr(selected_dev, "vendor", "Unknown"),
                "model": getattr(selected_dev, "model", "Unknown"),
                "serial": getattr(selected_dev, "serial_number", "Unknown"),
                "id": getattr(selected_dev, "id_", "Unknown"),
                "cti": self.selected_cti,
            }
            logger.info(f"Opening camera: {self.device_info['vendor']} {self.device_info['model']} (SN: {self.device_info['serial']})")

            # Create ImageAcquirer
            self.ia = self.harvester.create(target_index)

            # Access GenICam NodeMap for parameters
            node_map = getattr(self.ia.remote_device, "node_map", None)
            if node_map:
                # Configure Packet Size (GigE Vision)
                if hasattr(node_map, "GevSCPSPacketSize"):
                    try:
                        pkt = 9000 if self.jumbo_frames else self.packet_size
                        node_map.GevSCPSPacketSize.value = pkt
                        logger.info(f"Configured GevSCPSPacketSize: {pkt} bytes")
                    except Exception as e:
                        logger.debug(f"Could not set GevSCPSPacketSize: {e}")

                # Configure Exposure Time (in microseconds)
                if self.exposure_us and self.exposure_us > 0:
                    self.set_exposure_time(float(self.exposure_us))

                # Configure Gain
                if self.gain and self.gain > 0 and hasattr(node_map, "Gain"):
                    try:
                        node_map.Gain.value = float(self.gain)
                        logger.info(f"Configured Gain: {self.gain:.1f}")
                    except Exception as e:
                        logger.debug(f"Could not set Gain: {e}")

            self._is_opened = True
            logger.info("GenTL camera opened successfully.")
            return True

        except Exception as e:
            logger.error(f"Failed to open GenTL camera: {e}", exc_info=True)
            self.close()
            return False

    def start(self) -> bool:
        """Start acquisition."""
        if not self._is_opened or self.ia is None:
            logger.error("Cannot start: camera is not open.")
            return False
        if self._is_grabbing:
            return True

        try:
            self.ia.start()
            self._is_grabbing = True
            logger.info("GenTL camera acquisition started.")
            return True
        except Exception as e:
            logger.error(f"Failed to start GenTL acquisition: {e}")
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Fetch newest buffer and convert to standard OpenCV BGR image.
        Returns:
            (True, frame_bgr) on success,
            (False, None) on failure or timeout.
        """
        if not self._is_opened or not self._is_grabbing or self.ia is None:
            return False, None

        timeout_sec = max(self.timeout_ms / 1000.0, 0.1)

        try:
            with self.ia.fetch(timeout=timeout_sec) as buffer:
                payload = buffer.payload
                component = payload.components[0]

                width = component.width
                height = component.height
                fmt = getattr(component, "data_format", "Unknown")
                n_comp = int(getattr(component, "num_components_per_pixel", 1))

                data = component.data

                # Convert based on pixel format to OpenCV BGR
                if fmt in ["BGR8", "BGR8Packed"]:
                    frame_bgr = data.reshape((height, width, 3)).copy()

                elif fmt in ["RGB8", "RGB8Packed"]:
                    rgb = data.reshape((height, width, 3))
                    frame_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                elif fmt in ["Mono8"]:
                    mono = data.reshape((height, width))
                    frame_bgr = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)

                elif "BayerRG" in fmt:
                    bayer = data.reshape((height, width))
                    frame_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerRG2BGR)

                elif "BayerGB" in fmt:
                    bayer = data.reshape((height, width))
                    frame_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerGB2BGR)

                elif "BayerGR" in fmt:
                    bayer = data.reshape((height, width))
                    frame_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerGR2BGR)

                elif "BayerBG" in fmt:
                    bayer = data.reshape((height, width))
                    frame_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerBG2BGR)

                else:
                    # Fallback based on component count
                    if n_comp == 3:
                        frame_bgr = data.reshape((height, width, 3)).copy()
                    else:
                        mono = data.reshape((height, width))
                        frame_bgr = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)

                self.reconnect_count = 0
                return True, frame_bgr

        except Exception as e:
            logger.warning(f"GenTL fetch error or timeout: {e}")
            if self.reconnect and self.reconnect_count < self.max_reconnect_attempts:
                self._handle_reconnect()
            return False, None

    def _handle_reconnect(self):
        """Controlled reconnect on dropped connection."""
        self.reconnect_count += 1
        logger.info(f"Attempting GenTL camera reconnect ({self.reconnect_count}/{self.max_reconnect_attempts})...")
        time.sleep(1.0 * self.reconnect_count)
        self.stop()
        self.close()
        if self.open():
            if self.start():
                logger.info("GenTL camera reconnected successfully.")
                self.reconnect_count = 0

    def stop(self) -> bool:
        """Stop acquisition."""
        if not self._is_grabbing or self.ia is None:
            return True
        try:
            self.ia.stop()
            self._is_grabbing = False
            logger.info("GenTL acquisition stopped.")
            return True
        except Exception as e:
            logger.error(f"Error stopping GenTL acquisition: {e}")
            return False

    def close(self) -> None:
        """Cleanly destroy ImageAcquirer and reset Harvester."""
        self.stop()
        if self.ia is not None:
            try:
                self.ia.destroy()
            except Exception:
                pass
            self.ia = None

        if self.harvester is not None:
            try:
                self.harvester.reset()
            except Exception:
                pass
            self.harvester = None

        self._is_opened = False
        logger.info("GenTL camera resources released.")

    def is_opened(self) -> bool:
        return self._is_opened

    def set_exposure_time(self, exposure_us: float) -> bool:
        """Set exposure time in microseconds on GenTL / GenICam node map."""
        if not self.is_opened() or self.ia is None:
            logger.error("Cannot set exposure: GenTL camera is not open.")
            return False
        if exposure_us <= 0:
            logger.error(f"Invalid exposure value: {exposure_us} us (must be positive)")
            return False

        node_map = getattr(self.ia.remote_device, "node_map", None)
        if not node_map or not hasattr(node_map, "ExposureTime"):
            logger.error("ExposureTime feature not available on GenICam node map.")
            return False

        try:
            # Disable auto exposure first if supported
            if hasattr(node_map, "ExposureAuto"):
                try:
                    node_map.ExposureAuto.value = "Off"
                except Exception:
                    pass

            node_map.ExposureTime.value = float(exposure_us)
            applied = float(node_map.ExposureTime.value)
            tolerance = max(5.0, exposure_us * 0.02)
            if abs(applied - exposure_us) > tolerance:
                logger.error(f"GenTL exposure readback verification failed: requested {exposure_us:.1f} us, got {applied:.1f} us")
                return False

            self.exposure_us = applied
            logger.info(f"GenTL ExposureTime applied and verified: {applied:.1f} us (requested: {exposure_us:.1f} us)")
            return True
        except Exception as e:
            logger.error(f"Failed to set GenTL ExposureTime: {e}")
            return False

    def get_exposure_time(self) -> Optional[float]:
        """Query exposure time in microseconds from GenTL camera."""
        if not self.is_opened() or self.ia is None:
            return getattr(self, "exposure_us", None)
        node_map = getattr(self.ia.remote_device, "node_map", None)
        if node_map and hasattr(node_map, "ExposureTime"):
            try:
                val = float(node_map.ExposureTime.value)
                self.exposure_us = val
                return val
            except Exception:
                pass
        return getattr(self, "exposure_us", None)
