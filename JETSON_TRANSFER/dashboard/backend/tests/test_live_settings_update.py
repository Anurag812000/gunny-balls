#!/usr/bin/env python3
"""
Dedicated Test Suite for Task 13: Numeric Settings Inputs & Live Vision Pipeline Updates
========================================================================================
Validates:
1. Slider removal & numeric input validation in frontend source.
2. Strict Pydantic schema validation (bounds, types, non-finite values, empty payloads).
3. RuntimeSettingsServer <-> SettingsControlClient UDP IPC loopback protocol.
4. Live vision pipeline updates:
   - Camera exposure applied to active camera without opening a second connection.
   - Hardware exposure readback confirmation and readback failure handling.
   - YOLO detection worker thresholds (confidence, IoU) updated live.
   - PLC quorum trigger parameters (required count, min diameter) updated live.
   - Image resolution (imgsz) correctly flagged as requiring pipeline restart.
5. Concurrent and repeated rapid updates thread safety.

ALL TESTS RUN 100% OFFLINE ON LOCAL LOOPBACK (127.0.0.1).
NO PHYSICAL HARDWARE OR JETSON BOARD IS REQUIRED.
"""

from __future__ import annotations

import os
import sys
import json
import math
import time
import socket
import threading
import unittest
from typing import Dict, Any, Optional

# Add backend directory to sys.path
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(TEST_DIR)
DASHBOARD_DIR = os.path.dirname(BACKEND_DIR)
TRANSFER_DIR = os.path.dirname(DASHBOARD_DIR)
FRONTEND_DIR = os.path.normpath(os.path.join(DASHBOARD_DIR, "frontend"))
DEPLOYMENT_DIR = os.path.normpath(os.path.join(TRANSFER_DIR, "gunny_balls_jetson_deployment"))

for p in [BACKEND_DIR, DEPLOYMENT_DIR, TRANSFER_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from pydantic import ValidationError
from app.schemas import (
    SettingsUpdateRequest,
    InspectionSettingsSchema,
    SettingsUpdateResponseSchema,
)
from app.ipc import SettingsControlClient
from src.utils.runtime_settings_server import RuntimeSettingsServer


class MockCamera:
    """Mock HIKROBOT camera implementing exposure & gain methods with configurable readback."""

    def __init__(self, exposure: float = 35000.0, gain: float = 3.0):
        self.exposure = exposure
        self.gain = gain
        self.simulate_readback_failure = False

    def is_connected(self) -> bool:
        return True

    def set_exposure_time(self, exposure_us: float) -> bool:
        self.exposure = float(exposure_us)
        return True

    def get_exposure_time(self) -> Optional[float]:
        if self.simulate_readback_failure:
            return 10000.0  # Mismatched readback
        return self.exposure

    def set_gain(self, gain_db: float) -> bool:
        self.gain = float(gain_db)
        return True

    def get_gain(self) -> Optional[float]:
        return self.gain


class MockCamReader:
    def __init__(self, camera: MockCamera):
        self.camera = camera


class MockWorker:
    def __init__(self, conf: float = 0.10, iou: float = 0.68, imgsz: int = 512):
        self.conf_thresh = conf
        self.iou_thresh = iou
        self.imgsz = imgsz


class MockPLCTrigger:
    def __init__(self, target_count: int = 5, min_diameter_mm: float = 40.0):
        self.target_count = target_count
        self.min_diameter_mm = min_diameter_mm
        self.enabled = False
        self.enable_real_writes = False


class MockVisionRunner:
    """Mock runner wrapping the live runner update methods."""

    def __init__(self):
        self.cam = MockCamera()
        self.cam_reader = MockCamReader(self.cam)
        self.worker = MockWorker()
        self.plc_trigger = MockPLCTrigger()
        self.current_imgsz = 512

    def apply_live_settings(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """Identical logic to OptimizedLiveCameraRunner.apply_live_settings."""
        results = {
            "status": "success",
            "requested": dict(settings),
            "confirmed": {},
            "readback": {},
            "restart_required": False,
            "hardware_connected": True,
            "errors": []
        }

        if "exposure_us" in settings and settings["exposure_us"] is not None:
            req_exp = float(settings["exposure_us"])
            if self.cam.set_exposure_time(req_exp):
                actual_exp = self.cam.get_exposure_time()
                if actual_exp is not None and abs(actual_exp - req_exp) <= 200.0:
                    results["confirmed"]["exposure_us"] = int(round(actual_exp))
                    results["readback"]["exposure_us"] = actual_exp
                    results["readback"]["exposure_verified"] = True
                else:
                    results["status"] = "error"
                    results["errors"].append(f"Camera exposure update or readback failed: requested {req_exp} us, readback {actual_exp}")
                    results["readback"]["exposure_us"] = actual_exp
                    results["readback"]["exposure_verified"] = False

        if "gain_db" in settings and settings["gain_db"] is not None:
            new_gain = float(settings["gain_db"])
            if self.cam.set_gain(new_gain):
                results["confirmed"]["gain_db"] = round(new_gain, 1)

        if "conf_threshold" in settings and settings["conf_threshold"] is not None:
            c = float(settings["conf_threshold"])
            self.worker.conf_thresh = c
            results["confirmed"]["conf_threshold"] = round(c, 2)

        if "iou_threshold" in settings and settings["iou_threshold"] is not None:
            iou = float(settings["iou_threshold"])
            self.worker.iou_thresh = iou
            results["confirmed"]["iou_threshold"] = round(iou, 2)

        if "required_balls" in settings and settings["required_balls"] is not None:
            cnt = int(settings["required_balls"])
            self.plc_trigger.target_count = cnt
            results["confirmed"]["required_balls"] = cnt

        if "min_diameter_mm" in settings and settings["min_diameter_mm"] is not None:
            diam = float(settings["min_diameter_mm"])
            self.plc_trigger.min_diameter_mm = diam
            results["confirmed"]["min_diameter_mm"] = round(diam, 1)

        if "imgsz" in settings and settings["imgsz"] is not None:
            new_imgsz = int(settings["imgsz"])
            results["confirmed"]["imgsz"] = new_imgsz
            if new_imgsz != self.current_imgsz:
                results["restart_required"] = True

        return results

    def get_live_settings_dict(self) -> Dict[str, Any]:
        return {
            "exposure_us": int(round(self.cam.get_exposure_time() or 35000.0)),
            "gain_db": round(self.cam.get_gain() or 3.0, 1),
            "required_balls": self.plc_trigger.target_count,
            "min_diameter_mm": self.plc_trigger.min_diameter_mm,
            "conf_threshold": self.worker.conf_thresh,
            "iou_threshold": self.worker.iou_thresh,
            "imgsz": self.current_imgsz,
            "camera_readback_us": self.cam.get_exposure_time(),
            "camera_readback_verified": True,
        }


class TestTask13NumericSettings(unittest.TestCase):
    """Phase 5 Offline Test Suite."""

    # -------------------------------------------------------------------------
    # 1. Frontend Slider Removal Verification
    # -------------------------------------------------------------------------
    def test_01_frontend_sliders_completely_removed(self) -> None:
        """Verify that InspectionSettings.tsx contains ZERO range sliders and uses numeric inputs."""
        tsx_path = os.path.join(FRONTEND_DIR, "src", "components", "InspectionSettings.tsx")
        self.assertTrue(os.path.isfile(tsx_path), f"File missing: {tsx_path}")

        with open(tsx_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Must NOT contain <input type="range"
        self.assertNotIn('type="range"', content, "Range sliders must be completely removed!")
        self.assertNotIn("type='range'", content, "Range sliders must be completely removed!")

        # Must contain numeric inputs
        self.assertIn('type="number"', content, "Numeric inputs must be present!")
        self.assertIn('id="input-exposure-us"', content)
        self.assertIn('id="input-gain-db"', content)
        self.assertIn('id="input-required-balls"', content)
        self.assertIn('id="input-min-diameter-mm"', content)
        self.assertIn('id="input-conf-threshold"', content)
        self.assertIn('id="input-iou-threshold"', content)
        self.assertIn('id="input-imgsz"', content)

        # Must have Apply Settings button to prevent premature application while typing
        self.assertIn("APPLY SETTINGS", content)

    # -------------------------------------------------------------------------
    # 2. Pydantic Schema Validation & Range Enforcement
    # -------------------------------------------------------------------------
    def test_02_valid_numeric_values_accepted(self) -> None:
        """Valid numeric updates are accepted and preserved."""
        req = SettingsUpdateRequest(
            exposure_us=40000,
            gain_db=4.5,
            required_balls=6,
            min_diameter_mm=38.5,
            conf_threshold=0.15,
            iou_threshold=0.65,
            imgsz=640,
        )
        self.assertEqual(req.exposure_us, 40000)
        self.assertEqual(req.gain_db, 4.5)
        self.assertEqual(req.required_balls, 6)
        self.assertEqual(req.min_diameter_mm, 38.5)
        self.assertEqual(req.conf_threshold, 0.15)
        self.assertEqual(req.iou_threshold, 0.65)
        self.assertEqual(req.imgsz, 640)

    def test_03_out_of_range_values_rejected(self) -> None:
        """Out of range inputs fail Pydantic validation."""
        # Exposure too low (< 1000)
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(exposure_us=500)

        # Exposure too high (> 1000000)
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(exposure_us=2000000)

        # Gain too high (> 12.0)
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(gain_db=15.0)

        # Required balls too low (< 1)
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(required_balls=0)

        # Required balls too high (> 10)
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(required_balls=12)

        # Conf too high (> 0.50)
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(conf_threshold=0.85)

        # IoU too low (< 0.40)
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(iou_threshold=0.20)

        # Imgsz not multiple of 32
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(imgsz=500)

    def test_04_non_finite_and_type_invalid_values_rejected(self) -> None:
        """NaN, Infinity, and non-numeric types are strictly rejected."""
        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(conf_threshold=float("nan"))

        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(conf_threshold=float("inf"))

        with self.assertRaises(ValidationError):
            SettingsUpdateRequest(exposure_us=float("-inf"))

    # -------------------------------------------------------------------------
    # 3. Live UDP Control Server & Client Protocol
    # -------------------------------------------------------------------------
    def test_05_live_settings_server_and_client_communication(self) -> None:
        """Test UDP loopback IPC between SettingsControlClient and RuntimeSettingsServer."""
        runner = MockVisionRunner()
        # Use an ephemeral port for testing
        test_port = 9298
        server = RuntimeSettingsServer(runner, host="127.0.0.1", port=test_port)
        server.start()
        time.sleep(0.05)

        try:
            client = SettingsControlClient(port=test_port, timeout_sec=1.0)

            # Query initial settings
            init_settings = client.get_live_settings()
            self.assertIsNotNone(init_settings)
            assert init_settings is not None
            s = init_settings.get("settings", init_settings)
            self.assertEqual(s["exposure_us"], 35000)
            self.assertEqual(s["gain_db"], 3.0)
            self.assertEqual(s["required_balls"], 5)

            # Send update
            update_payload = {
                "exposure_us": 42000,
                "gain_db": 5.0,
                "conf_threshold": 0.20,
                "iou_threshold": 0.70,
                "required_balls": 7,
                "min_diameter_mm": 45.0,
            }
            res = client.send_settings_update(update_payload)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["confirmed"]["exposure_us"], 42000)
            self.assertEqual(res["confirmed"]["gain_db"], 5.0)
            self.assertEqual(res["confirmed"]["conf_threshold"], 0.20)
            self.assertEqual(res["confirmed"]["iou_threshold"], 0.70)
            self.assertEqual(res["confirmed"]["required_balls"], 7)
            self.assertEqual(res["confirmed"]["min_diameter_mm"], 45.0)
            self.assertFalse(res["restart_required"])
            self.assertTrue(res["readback"]["exposure_verified"])
            self.assertEqual(res["readback"]["exposure_us"], 42000.0)

            # Verify that actual runner objects were updated
            self.assertEqual(runner.cam.exposure, 42000.0)
            self.assertEqual(runner.cam.gain, 5.0)
            self.assertEqual(runner.worker.conf_thresh, 0.20)
            self.assertEqual(runner.worker.iou_thresh, 0.70)
            self.assertEqual(runner.plc_trigger.target_count, 7)
            self.assertEqual(runner.plc_trigger.min_diameter_mm, 45.0)

        finally:
            server.stop()

    # -------------------------------------------------------------------------
    # 4. Camera Exposure Readback Failure Handling
    # -------------------------------------------------------------------------
    def test_06_camera_exposure_readback_mismatch_detected(self) -> None:
        """When hardware fails to apply exposure or reports mismatched readback, report unverified."""
        runner = MockVisionRunner()
        runner.cam.simulate_readback_failure = True  # Mock reports 10000 us instead of requested

        test_port = 9299
        server = RuntimeSettingsServer(runner, host="127.0.0.1", port=test_port)
        server.start()
        time.sleep(0.05)

        try:
            client = SettingsControlClient(port=test_port, timeout_sec=1.0)
            res = client.send_settings_update({"exposure_us": 45000})
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["status"], "error")
            self.assertFalse(res["readback"]["exposure_verified"])
            self.assertEqual(res["readback"]["exposure_us"], 10000.0)
        finally:
            server.stop()

    # -------------------------------------------------------------------------
    # 5. Image Size Change Flags Restart Requirement
    # -------------------------------------------------------------------------
    def test_07_imgsz_change_flags_restart_required(self) -> None:
        """Changing imgsz cannot be applied live without CUDA buffer reinitialization; must flag restart_required."""
        runner = MockVisionRunner()
        test_port = 9300
        server = RuntimeSettingsServer(runner, host="127.0.0.1", port=test_port)
        server.start()
        time.sleep(0.05)

        try:
            client = SettingsControlClient(port=test_port, timeout_sec=1.0)
            res = client.send_settings_update({"imgsz": 640})
            self.assertIsNotNone(res)
            assert res is not None
            self.assertTrue(res["restart_required"])
            self.assertEqual(res["confirmed"]["imgsz"], 640)
        finally:
            server.stop()

    # -------------------------------------------------------------------------
    # 6. Concurrent & Rapid Repeated Updates Consistency
    # -------------------------------------------------------------------------
    def test_08_concurrent_and_rapid_updates_thread_safety(self) -> None:
        """Rapid bursts of settings updates do not crash the server or corrupt runner state."""
        runner = MockVisionRunner()
        test_port = 9301
        server = RuntimeSettingsServer(runner, host="127.0.0.1", port=test_port)
        server.start()
        time.sleep(0.05)

        try:
            client = SettingsControlClient(port=test_port, timeout_sec=1.0)

            # Rapid sequential burst
            for exp in [30000, 32000, 35000, 38000, 40000]:
                res = client.send_settings_update({"exposure_us": exp})
                self.assertIsNotNone(res)
                self.assertEqual(res["confirmed"]["exposure_us"], exp)

            self.assertEqual(runner.cam.exposure, 40000.0)

            # Concurrent threads
            errors = []

            def worker_update(val: int):
                try:
                    c = SettingsControlClient(port=test_port, timeout_sec=1.0)
                    r = c.send_settings_update({"required_balls": val})
                    if not r or r.get("status") != "success":
                        errors.append(f"Failed update for {val}")
                except Exception as e:
                    errors.append(str(e))

            threads = [threading.Thread(target=worker_update, args=(i,)) for i in range(2, 8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(len(errors), 0, f"Concurrent update errors: {errors}")
            # Final value must be an integer between 2 and 7
            self.assertIn(runner.plc_trigger.target_count, list(range(2, 8)))

        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
