#!/usr/bin/env python3
"""
Unit and Integration Tests for Camera Exposure Configuration and Hardware Application.

Verifies:
1. Canonical default exposure is 35000 microseconds (35 ms) across CLI parsers.
2. Explicit operator overrides (--exposure-us) take precedence.
3. Central configuration, legacy files, and startup services preserve 35000 us.
4. Correct microseconds units and conversions.
5. Robust error handling: negative/out-of-range values and SDK errors return False.
6. Hardware readback verification: setting is verified against read-back value.
7. CameraBackend, MockVideoCamera, and ThreadedCameraReader exposure APIs.
"""

import os
import sys
import json
import unittest
from unittest.mock import MagicMock, patch

# Ensure deployment package is on sys.path
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
DEP_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
ROOT_DIR = os.path.dirname(DEP_DIR)

if DEP_DIR not in sys.path:
    sys.path.insert(0, DEP_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.utils.config_manager import (
    get_system_config,
    apply_cli_overrides,
    DEFAULT_SYSTEM_CONFIG,
    CANONICAL_DEFAULT_EXPOSURE_US,
)
from src.camera.camera_interface import CameraBackend
from src.camera.mock_camera import MockVideoCamera
from src.camera.threaded_camera import ThreadedCameraReader
from src.camera.hikrobot_camera import HikrobotCamera
from src.camera.gentl_camera import GentlCamera


class TestCameraExposureDefaults(unittest.TestCase):
    """Test 1 & 2: Canonical default exposure is 35000 us, and CLI overrides work."""

    def test_canonical_constant_is_35000(self):
        """Canonical constant in config_manager must be exactly 35000 us."""
        self.assertEqual(CANONICAL_DEFAULT_EXPOSURE_US, 35000)
        self.assertEqual(DEFAULT_SYSTEM_CONFIG["camera"]["exposure_us"], 35000)

    def test_system_config_loader_returns_35000(self):
        """Active system configuration defaults to 35000 us."""
        cfg = get_system_config()
        self.assertEqual(cfg["camera"]["exposure_us"], 35000)
        self.assertFalse(cfg["camera"]["auto_exposure"])

    def test_cli_override_takes_precedence(self):
        """Explicit CLI argument overrides system config."""
        cfg = get_system_config()
        self.assertEqual(cfg["camera"]["exposure_us"], 35000)

        class Args:
            exposure_us = 24000

        overridden = apply_cli_overrides(cfg, Args())
        self.assertEqual(overridden["camera"]["exposure_us"], 24000)

    def test_cli_override_none_preserves_default(self):
        """Passing None for CLI exposure does not overwrite config."""
        cfg = get_system_config()

        class Args:
            exposure_us = None

        res = apply_cli_overrides(cfg, Args())
        self.assertEqual(res["camera"]["exposure_us"], 35000)

    def test_main_cli_parser_defaults_to_35000(self):
        """main.py parser default for --exposure-us must be 35000."""
        # Test importing and inspecting main.py parser
        main_py_candidates = [
            os.path.join(ROOT_DIR, "JETSON_TRANSFER", "main.py"),
            os.path.join(ROOT_DIR, "main.py"),
        ]
        found = False
        for cand in main_py_candidates:
            if os.path.isfile(cand):
                import argparse
                # Read file content and verify parser default
                with open(cand, "r", encoding="utf-8") as f:
                    content = f.read()
                self.assertIn('default=35000', content)
                self.assertIn('--exposure-us', content)
                found = True
                break
        self.assertTrue(found, "main.py launcher should exist and specify default=35000")

    def test_live_camera_app_optimized_parser_defaults_to_35000(self):
        """live_camera_app_optimized.py parser default for --exposure-us must be 35000."""
        script_path = os.path.join(DEP_DIR, "live_camera_app_optimized.py")
        with open(script_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn('parser.add_argument("--exposure-us", type=int, default=35000', content)


class TestConfigFilesAndServices(unittest.TestCase):
    """Test 3: Configuration files and service files specify 35000 us."""

    def test_system_config_json_content(self):
        """config/system_config.json must have exposure_us: 35000."""
        cfg_path = os.path.join(DEP_DIR, "config", "system_config.json")
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        self.assertEqual(data["camera"]["exposure_us"], 35000)
        self.assertFalse(data["camera"]["auto_exposure"])

    def test_camera_config_live_json_content(self):
        """config/camera_config_live.json must have exposure_us: 35000."""
        cfg_path = os.path.join(DEP_DIR, "config", "camera_config_live.json")
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        self.assertEqual(data["exposure_us"], 35000)

    def test_camera_config_json_content(self):
        """config/camera_config.json must have exposure_us: 35000."""
        cfg_path = os.path.join(DEP_DIR, "config", "camera_config.json")
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        self.assertEqual(data["exposure_us"], 35000)

    def test_service_file_specifies_35000(self):
        """main.service must invoke main.py with --exposure-us 35000."""
        service_path = os.path.join(ROOT_DIR, "JETSON_TRANSFER", "main.service")
        if os.path.isfile(service_path):
            with open(service_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("--exposure-us 35000", content)

    def test_desktop_file_specifies_35000(self):
        """gunny-balls-vision.desktop must invoke main.py with --exposure-us 35000."""
        desktop_path = os.path.join(ROOT_DIR, "JETSON_TRANSFER", "gunny-balls-vision.desktop")
        if os.path.isfile(desktop_path):
            with open(desktop_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("--exposure-us 35000", content)


class TestCameraBackendExposureApplication(unittest.TestCase):
    """Test 4, 5, 6: Units, conversions, error handling, and readback verification."""

    def test_mock_video_camera_exposure(self):
        """MockVideoCamera handles set and get exposure correctly."""
        cam = MockVideoCamera(source="nonexistent.mp4", exposure_us=35000.0)
        self.assertEqual(cam.get_exposure_time(), 35000.0)

        # Set new exposure
        ok = cam.set_exposure_time(42000.0)
        self.assertTrue(ok)
        self.assertEqual(cam.get_exposure_time(), 42000.0)

        # Invalid exposure
        self.assertFalse(cam.set_exposure_time(-100))
        self.assertFalse(cam.set_exposure_time(0))

    def test_threaded_camera_reader_delegation(self):
        """ThreadedCameraReader forwards set_exposure_time and get_exposure_time."""
        mock_cam = MockVideoCamera(source="nonexistent.mp4", exposure_us=35000.0)
        reader = ThreadedCameraReader(mock_cam)

        self.assertEqual(reader.get_exposure_time(), 35000.0)
        ok = reader.set_exposure_time(38000.0)
        self.assertTrue(ok)
        self.assertEqual(reader.get_exposure_time(), 38000.0)

    def test_hikrobot_camera_exposure_validation_offline(self):
        """HikrobotCamera rejects invalid exposure values when camera is not opened."""
        cam = HikrobotCamera(config={"exposure_us": 35000})
        self.assertEqual(cam.exposure_us, 35000.0)

        # Should return False when camera not opened
        self.assertFalse(cam.set_exposure_time(35000))
        self.assertFalse(cam.set_exposure_time(-500))
        self.assertFalse(cam.set_exposure_time(0))

    def test_hikrobot_camera_readback_verification_success(self):
        """HikrobotCamera verifies readback when SDK simulates camera hardware."""
        cam = HikrobotCamera(config={"exposure_us": 35000})
        cam._is_opened = True

        mock_cam_handle = MagicMock()
        mock_cam_handle.MV_CC_SetEnumValue.return_value = 0
        mock_cam_handle.MV_CC_SetFloatValue.return_value = 0

        # Simulate readback returning 35000.0
        with patch.object(cam, "get_float_value", return_value=35000.0):
            cam.cam = mock_cam_handle
            ok = cam.set_exposure_time(35000.0)
            self.assertTrue(ok)
            mock_cam_handle.MV_CC_SetEnumValue.assert_called_with("ExposureAuto", 0)
            mock_cam_handle.MV_CC_SetFloatValue.assert_called_with("ExposureTime", 35000.0)
            self.assertEqual(cam.exposure_us, 35000.0)

    def test_hikrobot_camera_readback_verification_failure(self):
        """HikrobotCamera fails if readback differs significantly from requested value."""
        cam = HikrobotCamera(config={"exposure_us": 35000})
        cam._is_opened = True

        mock_cam_handle = MagicMock()
        mock_cam_handle.MV_CC_SetEnumValue.return_value = 0
        mock_cam_handle.MV_CC_SetFloatValue.return_value = 0

        # Simulate hardware returning clamped 10000.0 instead of requested 35000.0
        with patch.object(cam, "get_float_value", return_value=10000.0):
            cam.cam = mock_cam_handle
            ok = cam.set_exposure_time(35000.0)
            self.assertFalse(ok)  # MUST NOT report success when readback fails

    def test_hikrobot_camera_sdk_error_handling(self):
        """HikrobotCamera fails if MV_CC_SetFloatValue returns error code."""
        cam = HikrobotCamera(config={"exposure_us": 35000})
        cam._is_opened = True

        mock_cam_handle = MagicMock()
        mock_cam_handle.MV_CC_SetEnumValue.return_value = 0
        mock_cam_handle.MV_CC_SetFloatValue.return_value = 0x80000007  # SDK error

        cam.cam = mock_cam_handle
        ok = cam.set_exposure_time(35000.0)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
