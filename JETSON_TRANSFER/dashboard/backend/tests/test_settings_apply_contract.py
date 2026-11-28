"""
Settings apply / restart / camera-state contract between the backend and a running vision process.

A real RuntimeSettingsServer (the vision process's control channel) runs on an ephemeral loopback
port with a fake runner; the backend endpoints talk to it through the real SettingsControlClient.
system_config.json writes go to a temporary copy (GUNNY_CONFIG_PATH), never to the project file.

Verifies:
  1. Only values the pipeline confirmed become the active settings; pending values are not shown as active.
  2. Partial failure: rejected values are reported, not cached and not persisted; accepted ones are.
  3. Total failure -> HTTP 400 and nothing persisted.
  4. GET /api/settings: live values when the vision process answers, VISION_OFFLINE (not live) otherwise.
  5. POST /api/vision/restart reaches the vision process; 503 when it is not reachable.
  6. Telemetry from a vision process still waiting for its camera (NO_INPUT) is not labelled synthetic,
     and /api/health reports the camera as not connected (mode NO_CAMERA_INPUT).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from typing import Any, Dict
from unittest import mock

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(TEST_DIR)
TRANSFER_DIR = os.path.dirname(os.path.dirname(BACKEND_DIR))
DEPLOYMENT_DIR = os.path.join(TRANSFER_DIR, "gunny_balls_jetson_deployment")
for p in (BACKEND_DIR, DEPLOYMENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import main as backend_main  # noqa: E402
from app.ipc import IPCTelemetryConsumer, SettingsControlClient  # noqa: E402
from app.mock_data import MOCK_SETTINGS  # noqa: E402
from app.schemas import SettingsUpdateRequest  # noqa: E402
from app.synthetic_publisher import create_synthetic_telemetry_dict  # noqa: E402
from src.utils.runtime_settings_server import RuntimeSettingsServer  # noqa: E402


class FakeRunner:
    """Answers like OptimizedLiveCameraRunner over the control channel."""

    def __init__(self) -> None:
        self.next_result: Dict[str, Any] = {}
        self.restart_reason = None
        self.live = {
            "exposure_us": 35010, "gain_db": 3.0, "conf_threshold": 0.10, "iou_threshold": 0.68,
            "min_diameter_mm": 40.0, "required_balls": 5, "imgsz": 512, "hardware_connected": True,
            "exposure_verified": True, "camera_readback_us": 35010.0, "input_source": "HIKROBOT_GIGE",
            "pending_restart": {}, "fixed_by_start_command": ["exposure_us", "imgsz"],
        }

    def apply_live_settings(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        return self.next_result

    def get_live_settings_dict(self) -> Dict[str, Any]:
        return dict(self.live)

    def request_restart(self, reason: str) -> Dict[str, Any]:
        self.restart_reason = reason
        return {"status": "success", "message": "Vision process is restarting"}


def run(coro):
    return asyncio.run(coro)


class TestSettingsApplyContract(unittest.TestCase):

    def setUp(self) -> None:
        # Persist into a temporary copy of system_config.json only
        src_cfg = os.path.join(DEPLOYMENT_DIR, "config", "system_config.json")
        self.tmpdir = tempfile.mkdtemp(prefix="gunny_cfg_test_")
        self.cfg_path = os.path.join(self.tmpdir, "system_config.json")
        shutil.copyfile(src_cfg, self.cfg_path)
        env = mock.patch.dict(os.environ, {"GUNNY_CONFIG_PATH": self.cfg_path})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

        self.snapshot = MOCK_SETTINGS.model_copy()
        self.addCleanup(self._restore_settings)

        self.runner = FakeRunner()
        self.server = RuntimeSettingsServer(self.runner, host="127.0.0.1", port=0)
        self.assertTrue(self.server.start())
        self.addCleanup(self.server.stop)
        port = self.server._socket.getsockname()[1]
        client = SettingsControlClient(port=port, timeout_sec=1.0)
        patcher = mock.patch.object(backend_main, "get_settings_control_client", return_value=client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _restore_settings(self) -> None:
        for k, v in self.snapshot.model_dump().items():
            setattr(MOCK_SETTINGS, k, v)

    def cfg(self) -> Dict[str, Any]:
        with open(self.cfg_path, encoding="utf-8-sig") as f:
            return json.load(f)

    def patch(self, **changes):
        res = run(backend_main.patch_settings(SettingsUpdateRequest(**changes)))
        return res.status_code, json.loads(res.body.decode())

    def test_only_confirmed_values_become_active(self) -> None:
        self.runner.next_result = {
            "status": "success", "confirmed": {"required_balls": 6}, "pending": {"exposure_us": 30000},
            "readback": {"exposure_verified": False}, "errors": [], "restart_required": False,
            "hardware_connected": False, "pending_restart": {}, "reverts_on_restart": ["exposure_us"],
            "message": "Camera not connected: camera values are stored and applied when the camera connects (not applied yet).",
        }
        before_exposure = MOCK_SETTINGS.exposure_us
        code, body = self.patch(required_balls=6, exposure_us=30000)
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "applied")
        self.assertEqual(body["confirmed"], {"required_balls": 6})
        self.assertEqual(body["pending"], {"exposure_us": 30000})
        self.assertIn("not applied yet", body["message"])
        self.assertIn("set again by the vision start command", body["message"])
        self.assertEqual(MOCK_SETTINGS.required_balls, 6)
        self.assertEqual(MOCK_SETTINGS.exposure_us, before_exposure, "pending value is not shown as active")
        self.assertFalse(MOCK_SETTINGS.camera_readback_verified)
        cfg = self.cfg()
        self.assertEqual(cfg["quorum"]["min_ball_count"], 6)
        self.assertEqual(cfg["camera"]["exposure_us"], 30000, "stored for the next camera connection / start")

    def test_partial_failure_reports_and_persists_only_accepted(self) -> None:
        before_gain = self.cfg()["camera"]["gain_db"]
        self.runner.next_result = {
            "status": "error", "confirmed": {"conf_threshold": 0.2}, "pending": {},
            "readback": {"gain_db": 3.0, "gain_verified": False}, "errors": ["Camera rejected gain 9.0 dB"],
            "restart_required": False, "hardware_connected": True, "pending_restart": {}, "reverts_on_restart": [],
        }
        code, body = self.patch(conf_threshold=0.2, gain_db=9.0)
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "partial_failure")
        self.assertIn("Camera rejected gain", body["message"])
        self.assertEqual(MOCK_SETTINGS.conf_threshold, 0.2)
        self.assertNotEqual(MOCK_SETTINGS.gain_db, 9.0)
        cfg = self.cfg()
        self.assertEqual(cfg["model"]["conf_threshold"], 0.2)
        self.assertEqual(cfg["camera"]["gain_db"], before_gain, "rejected value is not persisted")

    def test_total_failure_is_http_400(self) -> None:
        before = self.cfg()
        self.runner.next_result = {
            "status": "error", "confirmed": {}, "pending": {}, "readback": {"exposure_verified": False},
            "errors": ["Camera exposure update or readback failed"], "restart_required": False,
            "hardware_connected": True, "pending_restart": {}, "reverts_on_restart": [],
        }
        code, body = self.patch(exposure_us=50000)
        self.assertEqual(code, 400)
        self.assertEqual(body["status"], "error")
        self.assertEqual(self.cfg(), before)

    def test_imgsz_pending_restart_is_persisted_not_active(self) -> None:
        self.runner.next_result = {
            "status": "success", "confirmed": {}, "pending": {}, "readback": {}, "errors": [],
            "restart_required": True, "hardware_connected": True, "pending_restart": {"imgsz": 640},
            "reverts_on_restart": [], "message": "Image size 640 px saved; the running pipeline still uses 512 px until the vision process is restarted.",
        }
        code, body = self.patch(imgsz=640)
        self.assertEqual(code, 200)
        self.assertTrue(body["restart_required"])
        self.assertEqual(body["pending_restart"], {"imgsz": 640})
        self.assertEqual(MOCK_SETTINGS.imgsz, self.snapshot.imgsz)
        self.assertEqual(MOCK_SETTINGS.pending_restart, {"imgsz": 640})
        self.assertEqual(self.cfg()["model"]["imgsz"], 640)

    def test_get_settings_live_then_offline(self) -> None:
        live = run(backend_main.get_settings())
        self.assertEqual(live.runtime_mode, "LIVE_INTEGRATED")
        self.assertTrue(live.hardware_connected)
        self.assertEqual(live.exposure_us, 35010)
        self.assertEqual(live.fixed_by_start_command, ["exposure_us", "imgsz"])
        self.server.stop()
        offline = run(backend_main.get_settings())
        self.assertEqual(offline.runtime_mode, "VISION_OFFLINE")
        self.assertFalse(offline.hardware_connected)
        self.assertFalse(offline.camera_readback_verified)
        self.assertEqual(offline.exposure_us, 35010, "last reported value, labelled not live")

    def test_restart_endpoint(self) -> None:
        res = run(backend_main.restart_vision())
        self.assertEqual(res.status_code, 202)
        self.assertIsNotNone(self.runner.restart_reason)
        self.server.stop()
        res = run(backend_main.restart_vision())
        self.assertEqual(res.status_code, 503)


class TestNoCameraInputClassification(unittest.TestCase):

    def test_waiting_for_camera_is_not_synthetic(self) -> None:
        consumer = IPCTelemetryConsumer(port=0)
        p = create_synthetic_telemetry_dict(sequence_id=1)
        p["timestamp"] = time.time()
        p["input_source"] = "NO_INPUT"
        p["is_simulation"] = False
        p["metrics"]["device"] = "cuda:0"
        p["metrics"]["camera_fps"] = 0.0
        p["total_balls"] = None
        p["qualifying_balls"] = None
        p["balls"] = []
        p["quorum_met"] = False
        p["inspection"] = {
            "condition_state": "INVALID", "valid": False, "invalid_reason": "CAMERA_NOT_CONNECTED",
            "result_age_ms": None, "camera_frame_age_ms": None, "max_result_age_ms": 250.0,
            "detection_seq": -1, "min_diameter_mm": 40.0, "required_balls": 5,
            "confirm_frames": 3, "rearm_frames": 3,
        }
        ok, reason = consumer.process_raw_message(json.dumps(p))
        self.assertTrue(ok, reason)
        diag = consumer.get_diagnostics()
        self.assertFalse(diag["is_synthetic"])
        self.assertEqual(diag["source_name"], "NO_CAMERA_INPUT")
        with mock.patch.object(backend_main, "get_ipc_consumer", return_value=consumer):
            health = run(backend_main.get_health())
        self.assertEqual(health.mode, "NO_CAMERA_INPUT")
        self.assertTrue(health.vision_engine_connected)
        self.assertFalse(health.camera_connected)


if __name__ == "__main__":
    unittest.main()
