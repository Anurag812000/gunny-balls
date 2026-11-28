#!/usr/bin/env python3
"""
Boot / recovery / live-settings tests for the vision runner (offline, no hardware).

The HIKROBOT camera and its threaded reader are replaced by in-process fakes; the PLC trigger runs
in dry-run (no writes, no network). Nothing here touches the real camera, PLC or display.

Covers:
  - camera not available at start: the runner keeps running (model loaded once), reports
    CAMERA_NOT_CONNECTED / NO_INPUT (not simulation), retries with back-off, never plays a recording
  - attempt limit, failed connection releases the half-open camera
  - connected camera that stops delivering frames -> run() returns failure (supervisor restart)
  - controlled restart request leaves the loop and main.py exits with code 75
  - dashboard settings: confirmed only when the camera / pipeline accepted them; pending without a
    camera; imgsz pending restart (or refused when fixed by the start command); reverts_on_restart
  - restart_vision action on the settings control channel
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from typing import Any, Dict, List, Optional
from unittest import mock

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
DEP_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
ROOT_DIR = os.path.dirname(DEP_DIR)
for _p in (DEP_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.plc.plc_trigger import PLCTrigger  # noqa: E402
from src.utils.runtime_settings_server import RuntimeSettingsServer  # noqa: E402

try:
    import numpy as np
    import live_camera_app_optimized as runner_mod  # requires numpy, cv2, torch, ultralytics
    _RUNNER_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on the local environment
    runner_mod = None
    _RUNNER_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


# =============================================================================
# Fakes
# =============================================================================
class FakeHikCamera:
    """Stands in for HikrobotCamera: open() fails `fail_opens` times (class-wide), then succeeds."""
    fail_opens = 0
    opens = 0
    instances: List["FakeHikCamera"] = []

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = dict(config or {})
        self._open = False
        self.closed = False
        FakeHikCamera.instances.append(self)

    def open(self) -> bool:
        FakeHikCamera.opens += 1
        if FakeHikCamera.opens <= FakeHikCamera.fail_opens:
            return False
        self._open = True
        return True

    def is_opened(self) -> bool:
        return self._open

    def close(self) -> None:
        self._open = False
        self.closed = True


class FakeReader:
    """Stands in for ThreadedCameraReader: delivers `frames` frames (class-wide), then nothing."""
    frames = 0
    instances: List["FakeReader"] = []

    def __init__(self, camera: FakeHikCamera) -> None:
        self.camera = camera
        self.stopped = False
        self.closed = False
        FakeReader.instances.append(self)

    def open(self) -> bool:
        return self.camera.open()

    def start(self) -> bool:
        return self.camera.is_opened()

    def read(self, wait_new: bool = False, timeout: Optional[float] = None):
        if FakeReader.frames > 0:
            FakeReader.frames -= 1
            time.sleep(0.01)
            return True, np.zeros((48, 64, 3), dtype=np.uint8)
        time.sleep(timeout or 0.05)
        return False, None

    def get_camera_fps(self) -> float:
        return 20.0

    def stop(self) -> bool:
        self.stopped = True
        return True

    def close(self) -> None:
        self.closed = True
        self.camera.close()


class FakeWorker:
    device = "cpu"
    imgsz = 512
    conf_thresh = 0.10
    iou_thresh = 0.68

    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.frames = 0

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def submit_frame(self, frame, ts) -> None:
        self.frames += 1

    def get_latest_detections(self):
        return [], 0.0, 0.0, 0.0, -1, 0.0


class FakePLCManager:
    enabled = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class FakeSettingsCamera:
    """Camera with SDK-like node access for the live-settings tests."""

    def __init__(self, exposure: float = 35000.0, gain: float = 3.0) -> None:
        self.exposure = exposure
        self.gain = gain
        self.reject_gain = False
        self.exposure_offset = 0.0

    def is_opened(self) -> bool:
        return True

    def set_exposure_time(self, value: float) -> bool:
        self.exposure = float(value) + self.exposure_offset
        return True

    def get_float_value(self, key: str) -> Optional[float]:
        return {"ExposureTime": self.exposure, "Gain": self.gain}.get(key)

    def set_gain(self, value: float) -> bool:
        if self.reject_gain:
            return False
        self.gain = float(value)
        return True


class _SettingsReader:
    def __init__(self, camera: Any) -> None:
        self.camera = camera


def make_runner(**overrides):
    """Runner object without __init__ (no model / camera / sockets), wired with fakes."""
    r = object.__new__(runner_mod.OptimizedLiveCameraRunner)
    r.config = {"camera": {"timeout_ms": 1000}}
    r.camera_ip = "192.168.10.10"
    r.exposure_us = 35000
    r.gain_db = 3.0
    r.video_fallback = None
    r.no_display = True
    r.is_video_mode = False
    r.cap = None
    r.cam_reader = None
    r.worker = FakeWorker()
    r.plc_manager = FakePLCManager()
    r.plc_trigger = PLCTrigger(enabled=True, enable_real_writes=False, calibration_file=None)
    r.plc_status = r.plc_trigger.get_status()
    r.max_result_age_s = 0.25
    r._last_frame_perf = None
    r.telemetry_publisher = None
    r.settings_server = None
    r._frame_write_warn_times = {}
    r.tracker = None
    r.max_reconnect_attempts = 0
    r.reconnect_delay = 0.5
    r._camera_connect_failures = 0
    r._next_camera_attempt = 0.0
    r.camera_stall_timeout = 30.0
    r._camera_connected_perf = None
    r.auto_video_fallback = False
    r.restart_requested = False
    r._restart_reason = None
    r._pending_restart = {}
    r._startup_fixed = set()
    for k, v in overrides.items():
        setattr(r, k, v)
    return r


@unittest.skipIf(runner_mod is None, f"runner module not importable: {_RUNNER_IMPORT_ERROR}")
class _CameraFakesBase(unittest.TestCase):
    def setUp(self) -> None:
        FakeHikCamera.fail_opens = 0
        FakeHikCamera.opens = 0
        FakeHikCamera.instances = []
        FakeReader.frames = 0
        FakeReader.instances = []
        p1 = mock.patch.object(runner_mod, "HikrobotCamera", FakeHikCamera)
        p2 = mock.patch.object(runner_mod, "ThreadedCameraReader", FakeReader)
        p1.start()
        p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        tmpdir = tempfile.mkdtemp(prefix="gunny_frame_test_")
        p3 = mock.patch.dict(os.environ, {"GUNNY_FRAME_PATH": os.path.join(tmpdir, "frame.jpg")})
        p3.start()
        self.addCleanup(p3.stop)


# =============================================================================
# Camera connection policy
# =============================================================================
class TestCameraConnectionPolicy(_CameraFakesBase):

    def test_waits_for_camera_reports_no_input_not_simulation(self) -> None:
        FakeHikCamera.fail_opens = 2
        r = make_runner()
        self.assertTrue(r._camera_wait_step(0.0), "a missing camera must not end the runner")
        self.assertIsNone(r.cam_reader)
        self.assertIsNone(r.cap)
        self.assertEqual(r.input_source, "NO_INPUT")
        self.assertFalse(r.is_simulation, "waiting for the camera is not simulation")
        self.assertEqual(r._inspection_invalid_reason(0.0, 1.0), "CAMERA_NOT_CONNECTED")
        st = r._refresh_inspection_validity(0.0, 1.0)
        self.assertEqual(st["condition_state"], "INVALID")
        self.assertEqual(st["desired_output"], 0)
        # the half-open camera of the failed attempt was released
        self.assertTrue(FakeReader.instances[0].closed)
        # before the retry delay: no new attempt
        self.assertTrue(r._camera_wait_step(0.1))
        self.assertEqual(FakeHikCamera.opens, 1)
        self.assertTrue(r._camera_wait_step(r._next_camera_attempt))   # 2nd attempt fails
        self.assertTrue(r._camera_wait_step(r._next_camera_attempt))   # 3rd attempt succeeds
        self.assertIsNotNone(r.cam_reader)
        self.assertEqual(r.input_source, "HIKROBOT_GIGE")
        self.assertEqual(r._camera_connect_failures, 0)
        self.assertIsNotNone(r._camera_connected_perf)

    def test_backoff_is_bounded(self) -> None:
        FakeHikCamera.fail_opens = 100
        r = make_runner(reconnect_delay=2.0)
        delays = []
        now = 0.0
        for _ in range(6):
            r._camera_wait_step(now)
            delays.append(round(r._next_camera_attempt - now, 3))
            now = r._next_camera_attempt
        self.assertEqual(delays, [2.0, 4.0, 8.0, 10.0, 10.0, 10.0])

    def test_attempt_limit_gives_up(self) -> None:
        FakeHikCamera.fail_opens = 100
        r = make_runner(max_reconnect_attempts=2)
        self.assertTrue(r._camera_wait_step(0.0))
        self.assertFalse(r._camera_wait_step(r._next_camera_attempt))

    def test_no_recording_fallback_unless_enabled(self) -> None:
        FakeHikCamera.fail_opens = 100
        with mock.patch.object(runner_mod.os.path, "exists", return_value=True), \
                mock.patch.object(runner_mod.cv2, "VideoCapture") as vc:
            vc.return_value.isOpened.return_value = True
            r = make_runner()
            self.assertFalse(r.connect_camera())
            vc.assert_not_called()
            self.assertFalse(r.is_video_mode)
            dev = make_runner(auto_video_fallback=True)
            self.assertTrue(dev.connect_camera())
            vc.assert_called_once()
            self.assertEqual(dev.input_source, "SIMULATION_VIDEO_FALLBACK")
            self.assertTrue(dev.is_simulation)

    def test_stall_detection(self) -> None:
        r = make_runner(camera_stall_timeout=5.0)
        self.assertFalse(r._camera_stalled(100.0), "no camera connected -> handled by the connect loop")
        r.cam_reader = FakeReader(FakeHikCamera())
        r._camera_connected_perf = 100.0
        self.assertFalse(r._camera_stalled(104.0))
        self.assertTrue(r._camera_stalled(105.5), "no frame at all since connecting")
        r._last_frame_perf = 105.0
        self.assertFalse(r._camera_stalled(109.0))
        self.assertTrue(r._camera_stalled(110.5))
        r.camera_stall_timeout = 0.0
        self.assertFalse(r._camera_stalled(1000.0), "0 disables the watchdog")


# =============================================================================
# Live loop with fake camera
# =============================================================================
class TestRunLoop(_CameraFakesBase):

    def _run_in_thread(self, r, timeout: float = 15.0):
        result: Dict[str, Any] = {}

        def target():
            result["ok"] = r.run()

        t = threading.Thread(target=target, daemon=True)
        t.start()
        return t, result

    def test_boot_wait_then_frames_then_camera_loss_exits_for_restart(self) -> None:
        FakeHikCamera.fail_opens = 2
        FakeReader.frames = 15
        r = make_runner(camera_stall_timeout=0.5)
        reasons: List[Optional[str]] = []
        orig = r._refresh_inspection_validity

        def spy(det_t_acq, now_perf):
            st = orig(det_t_acq, now_perf)
            if not reasons or reasons[-1] != st.get("invalid_reason"):
                reasons.append(st.get("invalid_reason"))
            return st

        r._refresh_inspection_validity = spy
        t, result = self._run_in_thread(r)
        t.join(15.0)
        self.assertFalse(t.is_alive(), "run() must end after the camera is lost")
        self.assertIs(result.get("ok"), False, "camera loss -> failure exit (supervisor restarts)")
        self.assertFalse(r.restart_requested)
        self.assertEqual(FakeHikCamera.opens, 3, "two failed attempts, then connected")
        self.assertEqual(reasons[0], "CAMERA_NOT_CONNECTED")
        self.assertIn("CAMERA_FRAMES_STALE", reasons, "lost frames are reported before the restart")
        self.assertGreaterEqual(r.worker.frames, 15)
        self.assertTrue(r.worker.stopped)
        self.assertTrue(FakeReader.instances[-1].stopped, "camera released in the cleanup")
        self.assertEqual(r.plc_status.get("desired_output"), 0)

    def test_controlled_restart_leaves_loop(self) -> None:
        FakeReader.frames = 10 ** 6
        r = make_runner()
        t, result = self._run_in_thread(r)
        time.sleep(0.5)
        res = r.request_restart("test")
        self.assertEqual(res["status"], "success")
        t.join(10.0)
        self.assertFalse(t.is_alive())
        self.assertIs(result.get("ok"), False)
        self.assertTrue(r.restart_requested)


# =============================================================================
# Live settings: confirmed vs pending vs restart
# =============================================================================
@unittest.skipIf(runner_mod is None, f"runner module not importable: {_RUNNER_IMPORT_ERROR}")
class TestLiveSettingsConfirmation(unittest.TestCase):

    def live_runner(self, **kw):
        cam = FakeSettingsCamera()
        r = make_runner(cam_reader=_SettingsReader(cam), **kw)
        return r, cam

    def test_camera_values_confirmed_from_readback(self) -> None:
        r, cam = self.live_runner()
        cam.exposure_offset = 12.0     # camera rounds to its own increment
        res = r.apply_live_settings({"exposure_us": 40000, "gain_db": 5.0})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["confirmed"]["exposure_us"], 40012, "confirmed = camera read-back")
        self.assertTrue(res["readback"]["exposure_verified"])
        self.assertEqual(res["confirmed"]["gain_db"], 5.0)
        self.assertTrue(res["readback"]["gain_verified"])
        self.assertTrue(res["hardware_connected"])
        live = r.get_live_settings_dict()
        self.assertTrue(live["exposure_verified"])
        self.assertEqual(live["exposure_us"], 40012)

    def test_rejected_gain_is_not_confirmed(self) -> None:
        r, cam = self.live_runner()
        cam.reject_gain = True
        res = r.apply_live_settings({"gain_db": 9.0, "conf_threshold": 0.2})
        self.assertEqual(res["status"], "error")
        self.assertNotIn("gain_db", res["confirmed"])
        self.assertEqual(res["confirmed"]["conf_threshold"], 0.2, "other values still applied")
        self.assertEqual(r.gain_db, 3.0, "runner keeps the gain the camera actually has")

    def test_without_camera_values_are_pending_not_confirmed(self) -> None:
        r = make_runner()
        res = r.apply_live_settings({"exposure_us": 30000, "gain_db": 2.0, "required_balls": 6})
        self.assertFalse(res["hardware_connected"])
        self.assertNotIn("exposure_us", res["confirmed"])
        self.assertNotIn("gain_db", res["confirmed"])
        self.assertEqual(res["pending"], {"exposure_us": 30000, "gain_db": 2.0})
        self.assertEqual(res["confirmed"]["required_balls"], 6)
        self.assertEqual(r.plc_trigger.target_count, 6)
        self.assertIn("not applied yet", res["message"])
        # used for the next camera connection
        self.assertEqual(r.exposure_us, 30000)
        live = r.get_live_settings_dict()
        self.assertFalse(live["exposure_verified"])
        self.assertFalse(live["hardware_connected"])

    def test_condition_settings_apply_to_trigger(self) -> None:
        r = make_runner()
        res = r.apply_live_settings({"min_diameter_mm": 45.0, "required_balls": 4})
        self.assertEqual(res["confirmed"], {"min_diameter_mm": 45.0, "required_balls": 4})
        self.assertEqual(r.plc_trigger.min_diameter_mm, 45.0)
        self.assertEqual(r.plc_trigger.target_count, 4)

    def test_imgsz_pending_restart_when_not_fixed(self) -> None:
        r = make_runner()
        res = r.apply_live_settings({"imgsz": 640})
        self.assertNotIn("imgsz", res["confirmed"], "not active until restarted")
        self.assertEqual(res["pending_restart"], {"imgsz": 640})
        self.assertTrue(res["restart_required"])
        self.assertEqual(r.get_live_settings_dict()["imgsz"], 512)
        self.assertEqual(r.get_live_settings_dict()["pending_restart"], {"imgsz": 640})
        # setting it back clears the pending restart
        res = r.apply_live_settings({"imgsz": 512})
        self.assertEqual(res["confirmed"]["imgsz"], 512)
        self.assertFalse(res["restart_required"])

    def test_imgsz_refused_when_fixed_by_start_command(self) -> None:
        r = make_runner(_startup_fixed={"imgsz", "exposure_us", "conf_threshold"})
        res = r.apply_live_settings({"imgsz": 640, "conf_threshold": 0.12})
        self.assertEqual(res["status"], "error")
        self.assertIn("fixed by the vision start command", res["errors"][0])
        self.assertEqual(res["pending_restart"], {})
        self.assertEqual(res["confirmed"]["conf_threshold"], 0.12)
        self.assertEqual(res["reverts_on_restart"], ["conf_threshold"])
        self.assertEqual(r.get_live_settings_dict()["fixed_by_start_command"],
                         ["conf_threshold", "exposure_us", "imgsz"])


# =============================================================================
# Control channel: restart action
# =============================================================================
class TestRestartAction(unittest.TestCase):

    def test_restart_vision_action(self) -> None:
        class Runner:
            def __init__(self) -> None:
                self.reason = None

            def request_restart(self, reason: str) -> Dict[str, Any]:
                self.reason = reason
                return {"status": "success", "message": "restarting"}

        runner = Runner()
        server = RuntimeSettingsServer(runner, host="127.0.0.1", port=0)
        # port 0: bind an ephemeral port, then read it back
        self.assertTrue(server.start())
        self.addCleanup(server.stop)
        port = server._socket.getsockname()[1]
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(2.0)
        self.addCleanup(sock.close)
        sock.sendto(json.dumps({"action": "restart_vision", "reason": "unit test"}).encode(), ("127.0.0.1", port))
        data, _ = sock.recvfrom(65536)
        self.assertEqual(json.loads(data.decode())["status"], "success")
        self.assertEqual(runner.reason, "unit test")


# =============================================================================
# main.py exit codes (supervisor contract)
# =============================================================================
class TestMainExitCodes(unittest.TestCase):

    def run_main(self, behaviour: str) -> int:
        class FakeRunner:
            def __init__(self, **kwargs) -> None:
                FakeRunner.kwargs = kwargs
                self.restart_requested = False

            def run(self) -> bool:
                if behaviour == "ok":
                    return True
                if behaviour == "restart":
                    self.restart_requested = True
                return False

        fake_mod = types.ModuleType("gunny_balls_jetson_deployment.live_camera_app_optimized")
        fake_mod.OptimizedLiveCameraRunner = FakeRunner
        import importlib
        old_int = signal.getsignal(signal.SIGINT)
        old_term = signal.getsignal(signal.SIGTERM)
        try:
            with mock.patch.dict(sys.modules, {"gunny_balls_jetson_deployment.live_camera_app_optimized": fake_mod}):
                main_mod = importlib.import_module("main")
                with mock.patch.object(sys, "argv", ["main.py", "--allow-multiple", "--no-display",
                                                     "--camera-stall-timeout", "12"]):
                    rc = main_mod.main()
        finally:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)
        self.last_kwargs = FakeRunner.kwargs
        return rc

    def test_exit_codes(self) -> None:
        self.assertEqual(self.run_main("ok"), 0)
        self.assertEqual(self.run_main("fail"), 1)
        self.assertEqual(self.run_main("restart"), 75)
        self.assertEqual(self.last_kwargs["camera_stall_timeout"], 12.0)
        self.assertEqual(self.last_kwargs["max_reconnect_attempts"], 15)
        # start-command values are unchanged (production defaults)
        self.assertEqual(self.last_kwargs["exposure_us"], 35000)
        self.assertEqual(self.last_kwargs["imgsz"], 960)


if __name__ == "__main__":
    unittest.main()
