"""
HIKROBOT / Hikvision MVS GigE Vision Camera Adapter for Ganny Ball Project.

Encapsulates camera discovery, connection, frame acquisition, and pixel
format conversion using the HIKROBOT MVS SDK (MvCameraControl).

Exposes a clean, stable camera interface:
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

logger = logging.getLogger("GannyBall.Camera")

# =============================================================================
# MVS SDK Discovery & Import
# =============================================================================
_SDK_IMPORTED = False
MvCamera = None
MV_CC_DEVICE_INFO_LIST = None
MV_CC_DEVICE_INFO = None
MV_GIGE_DEVICE = 0x00000001
MV_USB_DEVICE = 0x00000002
MV_ACCESS_Exclusive = 1
MV_FRAME_OUT_INFO_EX = None
MVCC_INTVALUE = None
MVCC_FLOATVALUE = None
MVCC_ENUMVALUE = None
MVCC_STRINGVALUE = None
PixelType_Gvsp_BGR8_Packed = None
PixelType_Gvsp_RGB8_Packed = None
PixelType_Gvsp_Mono8 = None
PixelType_Gvsp_BayerRG8 = None
PixelType_Gvsp_BayerGB8 = None
PixelType_Gvsp_BayerGR8 = None
PixelType_Gvsp_BayerBG8 = None


def find_and_import_mvs_sdk() -> bool:
    """
    Search standard installation directories on Windows and Linux for MVS SDK
    Python bindings (MvImport), add them to sys.path, and import required modules.
    """
    global _SDK_IMPORTED
    global MvCamera, MV_CC_DEVICE_INFO_LIST, MV_CC_DEVICE_INFO
    global MV_GIGE_DEVICE, MV_USB_DEVICE, MV_ACCESS_Exclusive
    global MV_FRAME_OUT_INFO_EX, MVCC_INTVALUE, MVCC_FLOATVALUE, MVCC_ENUMVALUE, MVCC_STRINGVALUE
    global PixelType_Gvsp_BGR8_Packed, PixelType_Gvsp_RGB8_Packed, PixelType_Gvsp_Mono8
    global PixelType_Gvsp_BayerRG8, PixelType_Gvsp_BayerGB8, PixelType_Gvsp_BayerGR8, PixelType_Gvsp_BayerBG8

    if _SDK_IMPORTED:
        return True

    candidate_paths = [
        # Environment variables
        os.environ.get("MVCAM_COMMON_RUNENV", ""),
        os.path.join(os.environ.get("MVCAM_COMMON_RUNENV", ""), "Python"),
        # Windows standard locations
        r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport",
        r"C:\Program Files\MVS\Development\Samples\Python\MvImport",
        r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64",
        r"C:\Program Files\Common Files\MVS\Runtime\Win64_x64",
        # Linux / Jetson (JetPack / aarch64) locations
        "/opt/MVS/Samples/aarch64/Python/MvImport",
        "/opt/MVS/Development/Samples/Python/MvImport",
        "/opt/MVS/Samples/64/Python/MvImport",
        "/opt/MVS/lib/64",
        "/opt/MVS/lib/aarch64",
    ]

    for p in candidate_paths:
        if p and os.path.exists(p):
            if p not in sys.path:
                sys.path.insert(0, p)
                logger.debug(f"Added MVS candidate path to sys.path: {p}")
            if sys.platform == "win32":
                os.environ["PATH"] = p + ";" + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(p)
                    except Exception:
                        pass

    try:
        from MvCameraControl_class import MvCamera as _MvCamera
        from CameraParams_header import (
            MV_CC_DEVICE_INFO_LIST as _MV_CC_DEVICE_INFO_LIST,
            MV_CC_DEVICE_INFO as _MV_CC_DEVICE_INFO,
            MV_FRAME_OUT_INFO_EX as _MV_FRAME_OUT_INFO_EX,
            MVCC_INTVALUE as _MVCC_INTVALUE,
            MVCC_FLOATVALUE as _MVCC_FLOATVALUE,
            MVCC_ENUMVALUE as _MVCC_ENUMVALUE,
            MVCC_STRINGVALUE as _MVCC_STRINGVALUE,
        )
        from CameraParams_const import (
            MV_GIGE_DEVICE as _MV_GIGE_DEVICE,
            MV_USB_DEVICE as _MV_USB_DEVICE,
            MV_ACCESS_Exclusive as _MV_ACCESS_Exclusive,
        )
        from PixelType_header import (
            PixelType_Gvsp_BGR8_Packed as _PixelType_Gvsp_BGR8_Packed,
            PixelType_Gvsp_RGB8_Packed as _PixelType_Gvsp_RGB8_Packed,
            PixelType_Gvsp_Mono8 as _PixelType_Gvsp_Mono8,
            PixelType_Gvsp_BayerRG8 as _PixelType_Gvsp_BayerRG8,
            PixelType_Gvsp_BayerGB8 as _PixelType_Gvsp_BayerGB8,
            PixelType_Gvsp_BayerGR8 as _PixelType_Gvsp_BayerGR8,
            PixelType_Gvsp_BayerBG8 as _PixelType_Gvsp_BayerBG8,
        )

        MvCamera = _MvCamera
        MV_CC_DEVICE_INFO_LIST = _MV_CC_DEVICE_INFO_LIST
        MV_CC_DEVICE_INFO = _MV_CC_DEVICE_INFO
        MV_GIGE_DEVICE = _MV_GIGE_DEVICE
        MV_USB_DEVICE = _MV_USB_DEVICE
        MV_ACCESS_Exclusive = _MV_ACCESS_Exclusive
        MV_FRAME_OUT_INFO_EX = _MV_FRAME_OUT_INFO_EX
        MVCC_INTVALUE = _MVCC_INTVALUE
        MVCC_FLOATVALUE = _MVCC_FLOATVALUE
        MVCC_ENUMVALUE = _MVCC_ENUMVALUE
        MVCC_STRINGVALUE = _MVCC_STRINGVALUE
        PixelType_Gvsp_BGR8_Packed = _PixelType_Gvsp_BGR8_Packed
        PixelType_Gvsp_RGB8_Packed = _PixelType_Gvsp_RGB8_Packed
        PixelType_Gvsp_Mono8 = _PixelType_Gvsp_Mono8
        PixelType_Gvsp_BayerRG8 = _PixelType_Gvsp_BayerRG8
        PixelType_Gvsp_BayerGB8 = _PixelType_Gvsp_BayerGB8
        PixelType_Gvsp_BayerGR8 = _PixelType_Gvsp_BayerGR8
        PixelType_Gvsp_BayerBG8 = _PixelType_Gvsp_BayerBG8

        _SDK_IMPORTED = True
        try:
            MvCamera.MV_CC_Initialize()
        except Exception as e:
            logger.debug(f"MV_CC_Initialize note: {e}")
        logger.info("Successfully loaded and initialized HIKROBOT MVS SDK.")
        return True
    except ImportError as e:
        logger.debug(f"HIKROBOT MVS SDK import failed: {e}")
        return False


# =============================================================================
# Helper Utilities
# =============================================================================
def decode_bytes(byte_array) -> str:
    """Decode a ctypes byte array or char array to a clean string."""
    try:
        raw = bytes(byte_array)
        return raw.split(b"\x00")[0].decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def format_ip(ip_int: int) -> str:
    """Convert an integer representation of an IPv4 address to standard dot notation."""
    return f"{(ip_int >> 24) & 0xFF}.{(ip_int >> 16) & 0xFF}.{(ip_int >> 8) & 0xFF}.{ip_int & 0xFF}"


def format_mac(mac_high: int, mac_low: int) -> str:
    """Format high and low MAC bytes into standard hex notation."""
    mac_bytes = [
        (mac_high >> 8) & 0xFF,
        mac_high & 0xFF,
        (mac_low >> 24) & 0xFF,
        (mac_low >> 16) & 0xFF,
        (mac_low >> 8) & 0xFF,
        mac_low & 0xFF,
    ]
    return ":".join(f"{b:02x}" for b in mac_bytes)


from .camera_interface import CameraBackend


# =============================================================================
# HikrobotCamera Class
# =============================================================================
class HikrobotCamera(CameraBackend):
    """
    Adapter class for HIKROBOT / Hikvision GigE Vision industrial camera (MV-CS050-10GC).
    Converts raw SDK buffers to standard BGR NumPy arrays for downstream inference.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        serial_number: Optional[str] = None,
        camera_ip: Optional[str] = None,
        timeout_ms: int = 1000,
        exposure_us: Optional[float] = None,
        gain_db: Optional[float] = None,
        pixel_format: str = "BGR8",
        enable_jumbo_frame: bool = False,
        reconnect: bool = True,
        max_reconnect_attempts: int = 3,
    ):
        cfg = config or {}
        self.serial_number = serial_number or cfg.get("serial_number") or ""
        self.camera_ip = camera_ip or cfg.get("camera_ip") or ""
        self.timeout_ms = int(cfg.get("timeout_ms") or timeout_ms)
        raw_exp = cfg.get("exposure_us") if cfg.get("exposure_us") is not None else exposure_us
        self.exposure_us = float(raw_exp) if raw_exp is not None else 35000.0
        self.gain_db = cfg.get("gain_db") if cfg.get("gain_db") is not None else gain_db
        self.pixel_format = cfg.get("pixel_format") or pixel_format
        self.enable_jumbo_frame = bool(cfg.get("enable_jumbo_frame", enable_jumbo_frame))
        self.reconnect = bool(cfg.get("reconnect", reconnect))
        self.max_reconnect_attempts = int(cfg.get("max_reconnect_attempts", max_reconnect_attempts))

        # State management
        self.cam = None
        self._is_opened = False
        self._is_grabbing = False
        self.payload_size = 0
        self.buffer = None
        self.frame_info = None
        self.reconnect_count = 0

        # Discovered camera metadata
        self.device_info: Dict[str, str] = {}

    @classmethod
    def enumerate_cameras(cls) -> List[Dict[str, Any]]:
        """
        Enumerate all connected HIKROBOT GigE and USB cameras.
        Returns a list of dictionaries with camera properties.
        """
        if not find_and_import_mvs_sdk():
            logger.warning("HIKROBOT MVS SDK is not installed or not in PATH.")
            return []

        import ctypes
        device_list = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, device_list)
        if ret != 0:
            logger.error(f"MV_CC_EnumDevices failed with error code: 0x{ret:08X}")
            return []

        discovered = []
        for i in range(device_list.nDeviceNum):
            mv_dev = ctypes.cast(device_list.pDeviceInfo[i], ctypes.POINTER(MV_CC_DEVICE_INFO)).contents
            dev_type = "GigE" if mv_dev.nTLayerType == MV_GIGE_DEVICE else "USB"

            if mv_dev.nTLayerType == MV_GIGE_DEVICE:
                gige = mv_dev.SpecialInfo.stGigEInfo
                ip = format_ip(gige.nCurrentIp)
                host_ip = format_ip(gige.nNetExport)
                subnet = format_ip(gige.nCurrentSubNetMask)
                model = decode_bytes(gige.chModelName)
                serial = decode_bytes(gige.chSerialNumber)
                user_name = decode_bytes(gige.chUserDefinedName)
            else:
                usb = mv_dev.SpecialInfo.stUsb3VInfo
                ip = "N/A"
                host_ip = "N/A"
                subnet = "N/A"
                model = decode_bytes(usb.chModelName)
                serial = decode_bytes(usb.chSerialNumber)
                user_name = decode_bytes(usb.chUserDefinedName)

            discovered.append({
                "index": i,
                "type": dev_type,
                "model": model or "Unknown",
                "serial": serial or "Unknown",
                "ip": ip,
                "host_ip": host_ip,
                "subnet": subnet,
                "user_name": user_name,
                "_raw_info": mv_dev,
            })

        return discovered

    def open(self) -> bool:
        """
        Discover, select, and open the HIKROBOT camera.
        Configures packet size, exposure, gain, and allocates memory buffers.
        """
        if self._is_opened:
            logger.info("Camera is already open.")
            return True

        if not find_and_import_mvs_sdk():
            raise RuntimeError(
                "HIKROBOT MVS SDK is not installed or could not be found.\n"
                "Please download and install MVS from: https://www.hikrobotics.com/en/machinevision/service/download\n"
                "On Windows: default path is C:\\Program Files (x86)\\MVS\\Development\\Samples\\Python\\MvImport\n"
                "On Jetson: default path is /opt/MVS/Samples/aarch64/Python/MvImport"
            )

        import ctypes

        devices = self.enumerate_cameras()
        if not devices:
            logger.error("No HIKROBOT GigE or USB cameras detected on the network.")
            return False

        logger.info(f"Discovered {len(devices)} camera(s):")
        for dev in devices:
            logger.info(f"  [{dev['index']}] Model: {dev['model']} | Serial: {dev['serial']} | IP: {dev['ip']} | Host NIC: {dev['host_ip']}")

        # Select target camera
        selected_dev = None
        if self.serial_number:
            for dev in devices:
                if self.serial_number.lower() in dev["serial"].lower():
                    selected_dev = dev
                    break

        if not selected_dev and self.camera_ip:
            for dev in devices:
                if dev["ip"] == self.camera_ip:
                    selected_dev = dev
                    break

        if not selected_dev:
            if len(devices) == 1:
                selected_dev = devices[0]
                logger.info(
                    f"Target serial '{self.serial_number}' / IP '{self.camera_ip}' not explicitly matched, "
                    f"but exactly 1 camera is connected ({selected_dev['model']}, SN: {selected_dev['serial']}, IP: {selected_dev['ip']}). "
                    f"Auto-selecting this camera."
                )
            elif not self.serial_number and not self.camera_ip:
                selected_dev = devices[0]
                logger.info(f"No specific camera specified, using first detected device: {selected_dev['model']} (SN: {selected_dev['serial']})")
            else:
                connected_summary = [f"{d['model']} (SN: {d['serial']}, IP: {d['ip']})" for d in devices]
                logger.error(
                    f"Camera matching serial '{self.serial_number}' or IP '{self.camera_ip}' not found among connected devices: "
                    f"{connected_summary}"
                )
                return False

        self.device_info = {
            "model": selected_dev["model"],
            "serial": selected_dev["serial"],
            "ip": selected_dev["ip"],
            "host_ip": selected_dev["host_ip"],
            "subnet": selected_dev["subnet"],
            "type": selected_dev["type"],
        }

        # Create camera handle
        self.cam = MvCamera()
        raw_info = selected_dev["_raw_info"]
        ret = self.cam.MV_CC_CreateHandle(raw_info)
        if ret != 0:
            logger.error(f"MV_CC_CreateHandle failed: 0x{ret:08X}")
            return False

        # Open device in exclusive mode
        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            logger.error(f"MV_CC_OpenDevice failed: 0x{ret:08X}")
            self.cam.MV_CC_DestroyHandle()
            self.cam = None
            return False

        # Configure internal driver ring buffer to prevent dropped frames under high throughput
        try:
            ret_node = self.cam.MV_CC_SetImageNodeNum(8)
            if ret_node == 0:
                logger.info("Configured driver ring buffer: 8 image nodes")
            else:
                logger.debug(f"MV_CC_SetImageNodeNum returned 0x{ret_node:08X}")
        except Exception as exc:
            logger.debug(f"Could not configure image nodes: {exc}")

        # GigE specific packet size and streaming delay optimization
        if selected_dev["type"] == "GigE":
            try:
                # Negotiate optimal packet size according to network interface MTU
                opt_pkt_size = self.cam.MV_CC_GetOptimalPacketSize()
                if opt_pkt_size > 0:
                    ret = self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", opt_pkt_size)
                    if ret == 0:
                        logger.info(f"Optimal GigE packet size configured: {opt_pkt_size} bytes")
                    else:
                        logger.warning(f"Failed to set GevSCPSPacketSize: 0x{ret:08X}")
                else:
                    ret = self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", 1500)
                    if ret == 0:
                        logger.info("Set GigE packet size to standard 1500 bytes")

                # Stream Channel Packet Delay: 0 allows wire-speed packet streaming without artificial pauses
                self.cam.MV_CC_SetIntValue("GevSCPD", 0)
            except Exception as exc:
                logger.warning(f"GigE packet optimization warning: {exc}")

        # Ensure free-running continuous acquisition mode with hardware trigger disabled
        try:
            self.cam.MV_CC_SetEnumValue("TriggerMode", 0)       # 0 = Off (free running)
            self.cam.MV_CC_SetEnumValue("AcquisitionMode", 2)   # 2 = Continuous
        except Exception as exc:
            logger.debug(f"Could not configure TriggerMode/AcquisitionMode: {exc}")

        # Configure Acquisition Frame Rate to maximize sensor throughput (~23.1 FPS)
        # Note: Camera exposure remains at configured value (35000 us); frame rate control
        # activates overlapped sensor readout at sensor capacity.
        self.set_frame_rate(23.1)

        # Configure Gain (if specified in dB)
        if self.gain_db is not None and self.gain_db >= 0:
            ret = self.cam.MV_CC_SetFloatValue("Gain", float(self.gain_db))
            if ret == 0:
                logger.info(f"Configured Gain: {self.gain_db:.1f} dB")
            else:
                logger.warning(f"Failed to set Gain: 0x{ret:08X}")

        # Query Payload Size for buffer allocation
        from CameraParams_header import MVCC_INTVALUE
        st_int_val = MVCC_INTVALUE()
        ctypes.memset(ctypes.byref(st_int_val), 0, ctypes.sizeof(st_int_val))
        ret = self.cam.MV_CC_GetIntValue("PayloadSize", st_int_val)
        if ret != 0 or st_int_val.nCurValue <= 0:
            logger.error(f"Failed to query PayloadSize: 0x{ret:08X}")
            self.close()
            return False

        self.payload_size = st_int_val.nCurValue
        self.buffer = (ctypes.c_ubyte * self.payload_size)()
        self.frame_info = MV_FRAME_OUT_INFO_EX()
        ctypes.memset(ctypes.byref(self.frame_info), 0, ctypes.sizeof(self.frame_info))

        self._is_opened = True

        # Configure Exposure Time (in microseconds)
        if self.exposure_us is not None and self.exposure_us > 0:
            exp_ok = self.set_exposure_time(float(self.exposure_us))
            if not exp_ok:
                logger.warning(f"Initial exposure configuration failed for {self.exposure_us:.1f} us")

        logger.info(f"Camera opened successfully: {self.device_info['model']} (SN: {self.device_info['serial']}, Payload: {self.payload_size} bytes)")
        return True

    def start(self) -> bool:
        """Start acquisition (grabbing frames)."""
        if not self._is_opened:
            logger.error("Cannot start acquisition: camera is not open.")
            return False

        if self._is_grabbing:
            return True

        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            logger.error(f"MV_CC_StartGrabbing failed: 0x{ret:08X}")
            return False

        self._is_grabbing = True
        logger.info("Camera acquisition started.")
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Acquire the latest frame and convert to standard OpenCV BGR image.
        Returns:
            (True, frame_bgr) on success,
            (False, None) on failure / timeout.
        """
        if not self._is_opened or not self._is_grabbing or self.cam is None:
            return False, None

        import ctypes

        ret = self.cam.MV_CC_GetOneFrameTimeout(
            self.buffer,
            self.payload_size,
            self.frame_info,
            self.timeout_ms
        )

        if ret != 0:
            logger.warning(f"Frame grab timeout or error (0x{ret:08X}) after {self.timeout_ms} ms")
            if self.reconnect and self.reconnect_count < self.max_reconnect_attempts:
                self._handle_reconnect()
            return False, None

        # Reset reconnect counter on success
        self.reconnect_count = 0

        width = self.frame_info.nWidth
        height = self.frame_info.nHeight
        pixel_type = self.frame_info.enPixelType

        raw_data = np.asarray(self.buffer, dtype=np.uint8)

        # Convert to BGR based on pixel format
        try:
            if pixel_type == PixelType_Gvsp_BGR8_Packed:
                frame_bgr = raw_data[:width * height * 3].reshape((height, width, 3)).copy()

            elif pixel_type == PixelType_Gvsp_RGB8_Packed:
                rgb = raw_data[:width * height * 3].reshape((height, width, 3))
                frame_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            elif pixel_type == PixelType_Gvsp_Mono8:
                mono = raw_data[:width * height].reshape((height, width))
                frame_bgr = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)

            elif pixel_type == PixelType_Gvsp_BayerRG8:
                bayer = raw_data[:width * height].reshape((height, width))
                frame_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerRG2BGR)

            elif pixel_type == PixelType_Gvsp_BayerGB8:
                bayer = raw_data[:width * height].reshape((height, width))
                frame_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerGB2BGR)

            elif pixel_type == PixelType_Gvsp_BayerGR8:
                bayer = raw_data[:width * height].reshape((height, width))
                frame_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerGR2BGR)

            elif pixel_type == PixelType_Gvsp_BayerBG8:
                bayer = raw_data[:width * height].reshape((height, width))
                frame_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerBG2BGR)

            else:
                # Fallback: check length and guess shape
                expected_3ch = width * height * 3
                if len(raw_data) >= expected_3ch:
                    frame_bgr = raw_data[:expected_3ch].reshape((height, width, 3)).copy()
                else:
                    mono = raw_data[:width * height].reshape((height, width))
                    frame_bgr = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)

            return True, frame_bgr

        except Exception as e:
            logger.error(f"Error converting frame buffer to OpenCV BGR: {e}")
            return False, None

    def _handle_reconnect(self):
        """Controlled reconnection attempt with exponential backoff."""
        self.reconnect_count += 1
        logger.info(f"Attempting camera reconnect ({self.reconnect_count}/{self.max_reconnect_attempts})...")
        time.sleep(1.0 * self.reconnect_count)
        self.stop()
        self.close()
        if self.open():
            if self.start():
                logger.info("Camera reconnected successfully.")
                self.reconnect_count = 0

    def stop(self) -> bool:
        """Stop acquisition."""
        if not self._is_grabbing or self.cam is None:
            return True

        ret = self.cam.MV_CC_StopGrabbing()
        self._is_grabbing = False
        logger.info("Camera acquisition stopped.")
        return ret == 0

    def close(self):
        """Release camera device and SDK handles."""
        self.stop()
        if self.cam is not None:
            try:
                self.cam.MV_CC_CloseDevice()
            except Exception:
                pass
            try:
                self.cam.MV_CC_DestroyHandle()
            except Exception:
                pass
            self.cam = None

        self._is_opened = False
        self.buffer = None
        logger.info("Camera resources released.")

    def is_opened(self) -> bool:
        """Check if camera is opened and ready."""
        return self._is_opened

    # OpenCV VideoCapture compatibility methods
    def release(self):
        self.close()

    def isOpened(self) -> bool:
        return self.is_opened()

    def get_int_value(self, key: str) -> Optional[int]:
        """Query integer camera property from MVS SDK."""
        if not self.is_opened() or self.cam is None or MVCC_INTVALUE is None:
            return None
        val = MVCC_INTVALUE()
        ret = self.cam.MV_CC_GetIntValue(key, val)
        return val.nCurValue if ret == 0 else None

    def get_float_value(self, key: str) -> Optional[float]:
        """Query float camera property from MVS SDK."""
        if not self.is_opened() or self.cam is None or MVCC_FLOATVALUE is None:
            return None
        val = MVCC_FLOATVALUE()
        ret = self.cam.MV_CC_GetFloatValue(key, val)
        return val.fCurValue if ret == 0 else None

    def get_enum_value(self, key: str) -> Optional[int]:
        """Query enum camera property from MVS SDK."""
        if not self.is_opened() or self.cam is None or MVCC_ENUMVALUE is None:
            return None
        val = MVCC_ENUMVALUE()
        ret = self.cam.MV_CC_GetEnumValue(key, val)
        return val.nCurValue if ret == 0 else None

    def get_camera_settings(self) -> Dict[str, Any]:
        """Query and return standard camera settings dictionary."""
        return {
            "Width": self.get_int_value("Width"),
            "Height": self.get_int_value("Height"),
            "PixelFormat": hex(self.get_enum_value("PixelFormat")) if self.get_enum_value("PixelFormat") is not None else None,
            "AcquisitionFrameRate": self.get_float_value("AcquisitionFrameRate"),
            "ResultingFrameRate": self.get_float_value("ResultingFrameRate"),
            "ExposureTime": self.get_float_value("ExposureTime"),
            "Gain": self.get_float_value("Gain"),
            "TriggerMode": self.get_enum_value("TriggerMode"),
            "AcquisitionMode": self.get_enum_value("AcquisitionMode"),
            "GevSCPSPacketSize": self.get_int_value("GevSCPSPacketSize"),
            "PayloadSize": self.get_int_value("PayloadSize"),
        }

    def set_exposure_time(self, exposure_us: float) -> bool:
        """
        Set exposure time in microseconds with range validation, auto-exposure disable,
        and hardware readback verification.
        """
        if not self.is_opened() or self.cam is None:
            logger.error("Cannot set exposure: camera is not connected/opened.")
            return False

        if exposure_us <= 0:
            logger.error(f"Invalid exposure value: {exposure_us} us (must be positive)")
            return False

        # Validate against hardware limits if SDK float query is available
        if MVCC_FLOATVALUE is not None:
            try:
                st_float = MVCC_FLOATVALUE()
                ret_range = self.cam.MV_CC_GetFloatValue("ExposureTime", st_float)
                if ret_range == 0 and st_float.fMax > 0:
                    min_exp = float(st_float.fMin)
                    max_exp = float(st_float.fMax)
                    if exposure_us < min_exp or exposure_us > max_exp:
                        logger.error(
                            f"Requested exposure {exposure_us:.1f} us is outside camera hardware limits "
                            f"[{min_exp:.1f} us, {max_exp:.1f} us]."
                        )
                        return False
            except Exception as e:
                logger.debug(f"Could not query ExposureTime bounds via SDK: {e}")

        # Turn off auto-exposure first (0 = MV_EXPOSURE_AUTO_MODE_OFF)
        ret_auto = self.cam.MV_CC_SetEnumValue("ExposureAuto", 0)
        if ret_auto != 0:
            logger.warning(f"Could not set ExposureAuto to Off (error: 0x{ret_auto:08X}), continuing...")

        ret = self.cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_us))
        if ret != 0:
            logger.error(f"Failed to set ExposureTime ({exposure_us:.1f} us): 0x{ret:08X}")
            return False

        # Read back applied value from camera hardware to verify
        readback = self.get_float_value("ExposureTime")
        if readback is not None:
            tolerance = max(5.0, exposure_us * 0.02)
            if abs(readback - exposure_us) > tolerance:
                logger.error(
                    f"Camera exposure readback verification failed: requested {exposure_us:.1f} us, "
                    f"but hardware reported {readback:.1f} us."
                )
                return False
            self.exposure_us = readback
            logger.info(f"Camera ExposureTime successfully applied and verified: {readback:.1f} us (requested: {exposure_us:.1f} us)")
        else:
            self.exposure_us = float(exposure_us)
            logger.info(f"Set camera ExposureTime to {exposure_us:.1f} us (readback unavailable)")

        return True

    def get_exposure_time(self) -> Optional[float]:
        """Query current verified exposure time in microseconds from camera hardware."""
        if not self.is_opened() or self.cam is None:
            return getattr(self, "exposure_us", None)
        val = self.get_float_value("ExposureTime")
        if val is not None:
            self.exposure_us = val
        return getattr(self, "exposure_us", val)

    def set_gain(self, gain_db: float) -> bool:
        """Set gain in decibels."""
        if not self.is_opened() or self.cam is None:
            return False
        # Turn off auto-gain first
        self.cam.MV_CC_SetEnumValue("GainAuto", 0)
        ret = self.cam.MV_CC_SetFloatValue("Gain", float(gain_db))
        if ret == 0:
            logger.info(f"Set camera Gain to {gain_db:.1f} dB")
            return True
        logger.warning(f"Failed to set Gain ({gain_db} dB): 0x{ret:08X}")
        return False

    def set_frame_rate(self, fps: float) -> bool:
        """
        Configure camera hardware frame rate limit (AcquisitionFrameRate).
        Enables AcquisitionFrameRateEnable and sets AcquisitionFrameRate up to hardware limit.
        """
        if not self.is_opened() or self.cam is None:
            return False
        try:
            ret_en = self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            if ret_en != 0:
                logger.debug(f"MV_CC_SetBoolValue AcquisitionFrameRateEnable returned 0x{ret_en:08X}")

            target_fps = float(fps)
            if MVCC_FLOATVALUE is not None:
                st_fps = MVCC_FLOATVALUE()
                ret_range = self.cam.MV_CC_GetFloatValue("AcquisitionFrameRate", st_fps)
                if ret_range == 0 and st_fps.fMax > 0:
                    target_fps = min(target_fps, float(st_fps.fMax))

            ret_val = self.cam.MV_CC_SetFloatValue("AcquisitionFrameRate", target_fps)
            if ret_val == 0:
                logger.info(f"Camera AcquisitionFrameRate set to {target_fps:.1f} FPS (Enable=True)")
                return True
            else:
                logger.warning(f"Failed to set AcquisitionFrameRate ({target_fps:.1f}): 0x{ret_val:08X}")
                return False
        except Exception as exc:
            logger.warning(f"Error configuring camera frame rate: {exc}")
            return False

    def get_frame_rate(self) -> Optional[float]:
        """Query current configured acquisition frame rate from camera hardware."""
        if not self.is_opened() or self.cam is None:
            return None
        return self.get_float_value("ResultingFrameRate") or self.get_float_value("AcquisitionFrameRate")


# =============================================================================
# Mock / Test Fallback Camera
# =============================================================================
class MockVideoCamera:
    """
    OpenCV-based fallback camera adapter implementing the exact same interface
    as HikrobotCamera. Used for offline testing and recorded videos.
    """

    def __init__(self, source: Any = 0):
        self.source = source
        self.cap = None
        self._is_opened = False

    def open(self) -> bool:
        self.cap = cv2.VideoCapture(self.source)
        self._is_opened = self.cap.isOpened()
        if self._is_opened:
            logger.info(f"Mock/Video camera opened from source: {self.source}")
        else:
            logger.error(f"Could not open source: {self.source}")
        return self._is_opened

    def start(self) -> bool:
        return self._is_opened

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._is_opened or self.cap is None:
            return False, None
        ret, frame = self.cap.read()
        if not ret:
            # If video reached end, loop video for continuous testing
            if isinstance(self.source, str) and os.path.exists(self.source):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
        return ret, frame

    def stop(self) -> bool:
        return True

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._is_opened = False

    def is_opened(self) -> bool:
        return self._is_opened

    def release(self):
        self.close()

    def isOpened(self) -> bool:
        return self.is_opened()

    def set_frame_rate(self, fps: float) -> bool:
        return True

    def get_frame_rate(self) -> Optional[float]:
        return 23.1
