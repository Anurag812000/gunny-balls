#!/usr/bin/env python3
"""
Condition -> PLC trigger synchronization tests (offline, no hardware).

The real PLCTrigger code talks Modbus TCP to an in-process fake PLC on 127.0.0.1 (FC06 write,
FC03 read). Nothing here connects to the real S7-1200.

Covers:
  - condition TRUE -> 1, FALSE -> 0, repeated transitions, debounce unchanged
  - write failure never reported as success; desired vs confirmed kept separate
  - disconnection and reconnection with resynchronization
  - INVALID inspection data distinguishable from a valid FALSE, desired output 0
  - dry-run / disabled modes never claim a confirmed write
  - periodic refresh keeps the PLC synchronized without write floods
  - FC03 read-back verification and FC06 echo verification
  - runner validity rules, non-live input and telemetry snapshot fields share one source
"""

from __future__ import annotations

import os
import socket
import struct
import sys
import threading
import time
import unittest
from typing import Callable, Dict, List, Optional, Tuple

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
DEP_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
ROOT_DIR = os.path.dirname(DEP_DIR)
for _p in (DEP_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.plc.plc_trigger import PLCTrigger, RawSocketModbusDriver  # noqa: E402


# =============================================================================
# Fake Modbus TCP PLC (FC06 / FC03) with fault injection
# =============================================================================
class FakeModbusPLC:
    def __init__(self, port: int = 0) -> None:
        self.registers: Dict[int, int] = {0: 999}
        self.write_history: List[Tuple[int, int]] = []
        self.read_count = 0
        self.connections = 0
        self.fail_writes = False          # reply with Modbus exception 0x86 / code 0x04
        self.echo_offset = 0              # reply with a wrong echo value (value + offset)
        self.store_override: Optional[int] = None   # PLC stores this instead of the written value
        self._lock = threading.Lock()
        self._clients: List[socket.socket] = []
        self._running = True
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", port))
        self._srv.listen(8)
        self._srv.settimeout(0.2)
        self.host = "127.0.0.1"
        self.port = self._srv.getsockname()[1]
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        while self._running:
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                self.connections += 1
                self._clients.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    @staticmethod
    def _recv_exact(conn: socket.socket, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return buf

    def _serve(self, conn: socket.socket) -> None:
        try:
            while self._running:
                hdr = self._recv_exact(conn, 7)
                tid, _pid, length, unit = struct.unpack(">HHHB", hdr)
                pdu = self._recv_exact(conn, length - 1)
                fc = pdu[0]
                with self._lock:
                    if fc == 0x06:
                        addr, val = struct.unpack(">HH", pdu[1:5])
                        if self.fail_writes:
                            resp = bytes([0x86, 0x04])
                        else:
                            stored = self.store_override if self.store_override is not None else val
                            self.registers[addr] = stored
                            self.write_history.append((addr, val))
                            resp = struct.pack(">BHH", 0x06, addr, (val + self.echo_offset) & 0xFFFF)
                    elif fc == 0x03:
                        addr, cnt = struct.unpack(">HH", pdu[1:5])
                        self.read_count += 1
                        vals = [self.registers.get(addr + i, 0) for i in range(cnt)]
                        resp = struct.pack(">BB", 0x03, 2 * cnt) + b"".join(struct.pack(">H", v) for v in vals)
                    else:
                        resp = bytes([fc | 0x80, 0x01])
                conn.sendall(struct.pack(">HHHB", tid, 0, len(resp) + 1, unit) + resp)
        except (ConnectionError, OSError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def drop_clients(self) -> None:
        """Simulate a broken link: close every client connection."""
        with self._lock:
            clients, self._clients = self._clients, []
        for c in clients:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                c.close()
            except OSError:
                pass

    def writes_of(self, value: int) -> int:
        with self._lock:
            return sum(1 for _, v in self.write_history if v == value)

    def stop(self) -> None:
        self._running = False
        self.drop_clients()
        try:
            self._srv.close()
        except OSError:
            pass


def wait_until(cond: Callable[[], bool], timeout: float = 4.0, step: float = 0.02) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(step)
    return cond()


def balls(n: int, diameter_mm: float = 45.0) -> List[dict]:
    """Tracked balls whose bbox gives the requested diameter at the default 1.538 px/mm scale."""
    px = diameter_mm * 1.5384615384615385
    return [{"track_id": i, "bbox": [10.0 * i, 10.0, 10.0 * i + px, 10.0 + px], "confidence": 0.9,
             "class_id": 0, "status": "matched"} for i in range(1, n + 1)]


class _TriggerTestBase(unittest.TestCase):
    use_raw_socket = False

    def setUp(self) -> None:
        self.plc = FakeModbusPLC()
        self.triggers: List[PLCTrigger] = []

    def tearDown(self) -> None:
        for t in self.triggers:
            try:
                t.stop()
            except Exception:
                pass
        self.plc.stop()

    def make(self, **kw) -> PLCTrigger:
        params = dict(host=self.plc.host, port=self.plc.port, timeout=0.5, target_count=5,
                      confirm_frames=3, rearm_frames=3, retry_interval=0.2, enabled=True,
                      enable_real_writes=True, calibration_file=None)
        params.update(kw)
        trig = PLCTrigger(**params)
        trig._px_per_mm = 1.5384615384615385
        trig.calibrator = None
        if self.use_raw_socket and trig.write_mode == "LIVE":
            trig._pymodbus_client = None
            trig._socket_client = RawSocketModbusDriver(self.plc.host, self.plc.port, unit_id=1, timeout=0.5)
            trig._using_pymodbus = False
        self.triggers.append(trig)
        return trig

    def started(self, **kw) -> PLCTrigger:
        trig = self.make(**kw)
        trig.start()
        # startup synchronization of the safe initial state 0
        self.assertTrue(wait_until(lambda: trig.get_status()["confirmed_output"] == 0), "initial sync to 0 failed")
        return trig


# =============================================================================
# Condition -> trigger mapping
# =============================================================================
class TestConditionToTrigger(_TriggerTestBase):

    def test_true_writes_one_and_false_writes_zero(self) -> None:
        trig = self.started()
        for _ in range(3):
            st = trig.process_tracked_balls(balls(5))
        self.assertEqual(st["condition_state"], "TRUE")
        self.assertEqual(st["desired_output"], 1)
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1))
        self.assertTrue(wait_until(lambda: trig.get_status()["confirmed_output"] == 1))

        for _ in range(3):
            st = trig.process_tracked_balls(balls(2))
        self.assertEqual(st["condition_state"], "FALSE")
        self.assertEqual(st["desired_output"], 0)
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 0))
        self.assertTrue(wait_until(lambda: trig.get_status()["confirmed_output"] == 0))
        self.assertTrue(trig.get_status()["in_sync"])

    def test_debounce_unchanged(self) -> None:
        trig = self.started()
        st = trig.process_tracked_balls(balls(5))
        st = trig.process_tracked_balls(balls(5))
        self.assertEqual(st["condition_state"], "FALSE", "condition must need confirm_frames=3")
        self.assertEqual(st["desired_output"], 0)
        st = trig.process_tracked_balls(balls(5))
        self.assertEqual(st["condition_state"], "TRUE")
        # two frames below target do not clear it (rearm_frames=3)
        trig.process_tracked_balls(balls(4))
        st = trig.process_tracked_balls(balls(4))
        self.assertEqual(st["condition_state"], "TRUE")
        st = trig.process_tracked_balls(balls(4))
        self.assertEqual(st["condition_state"], "FALSE")

    def test_strictly_greater_than_min_diameter(self) -> None:
        trig = self.started()
        for _ in range(3):
            st = trig.process_tracked_balls(balls(5, diameter_mm=40.0))
        self.assertEqual(st["qualifying_count"], 0)
        self.assertEqual(st["condition_state"], "FALSE")

    def test_repeated_transitions(self) -> None:
        trig = self.started()
        for cycle in range(3):
            for _ in range(3):
                trig.process_tracked_balls(balls(6))
            self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1), f"cycle {cycle} ON")
            for _ in range(3):
                trig.process_tracked_balls([])
            self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 0), f"cycle {cycle} OFF")
        values = [v for _, v in self.plc.write_history]
        self.assertEqual(values, [0, 1, 0, 1, 0, 1, 0], "exactly one write per transition (+ initial sync)")

    def test_no_duplicate_writes_while_condition_stable(self) -> None:
        trig = self.started()
        for _ in range(20):
            trig.process_tracked_balls(balls(5))
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1))
        time.sleep(0.3)
        self.assertEqual(self.plc.writes_of(1), 1, "refresh disabled: value written once")


# =============================================================================
# Failures, reconnection, confirmation
# =============================================================================
class TestWriteFailuresAndReconnect(_TriggerTestBase):

    def test_write_failure_not_reported_as_success(self) -> None:
        trig = self.started()
        self.plc.fail_writes = True
        for _ in range(3):
            trig.process_tracked_balls(balls(5))
        self.assertTrue(wait_until(lambda: trig.get_status()["last_write_ok"] is False))
        st = trig.get_status()
        self.assertEqual(st["condition_state"], "TRUE")
        self.assertEqual(st["desired_output"], 1)
        self.assertIsNone(st["confirmed_output"], "failed write must not be shown as confirmed")
        self.assertFalse(st["in_sync"])
        self.assertTrue(st["last_write_error"])
        self.assertGreaterEqual(st["total_failed"], 1)
        self.assertNotEqual(self.plc.registers.get(0), 1)

        # PLC recovers -> the desired value is retried and confirmed
        self.plc.fail_writes = False
        self.assertTrue(wait_until(lambda: trig.get_status()["confirmed_output"] == 1, timeout=6.0))
        self.assertEqual(self.plc.registers.get(0), 1)
        self.assertTrue(trig.get_status()["last_write_ok"])

    def test_disconnect_and_reconnect_resynchronizes(self) -> None:
        trig = self.started(refresh_interval=0.2)
        for _ in range(3):
            trig.process_tracked_balls(balls(5))
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1))
        connections_before = self.plc.connections

        self.plc.drop_clients()
        self.plc.registers[0] = 0   # e.g. PLC restarted and cleared the register
        self.assertTrue(wait_until(lambda: self.plc.connections > connections_before, timeout=6.0), "no reconnect")
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1, timeout=6.0), "not resynchronized")
        self.assertTrue(wait_until(lambda: trig.get_status()["in_sync"], timeout=3.0))

    def test_plc_unreachable_is_reported(self) -> None:
        self.plc.stop()
        trig = self.make()
        trig.start()
        for _ in range(3):
            st = trig.process_tracked_balls(balls(5))
        self.assertEqual(st["condition_state"], "TRUE")
        self.assertTrue(wait_until(lambda: trig.get_status()["last_write_ok"] is False, timeout=5.0))
        st = trig.get_status()
        self.assertFalse(st["connected"])
        self.assertIsNone(st["confirmed_output"])
        self.assertFalse(st["in_sync"])

    def test_readback_verified_and_mismatch(self) -> None:
        trig = self.started(readback_verify=True)
        self.assertTrue(wait_until(lambda: trig.get_status()["readback_status"] == "VERIFIED"))
        self.plc.store_override = 0   # PLC program keeps the register at 0
        for _ in range(3):
            trig.process_tracked_balls(balls(5))
        self.assertTrue(wait_until(lambda: trig.get_status()["readback_status"] == "MISMATCH"))
        st = trig.get_status()
        self.assertEqual(st["confirmed_output"], 1, "FC06 acknowledged the write")
        self.assertEqual(st["readback_value"], 0, "read-back reports the real register value")

    def test_fc06_echo_mismatch_is_failure(self) -> None:
        trig = self.started()
        self.plc.echo_offset = 5
        for _ in range(3):
            trig.process_tracked_balls(balls(5))
        self.assertTrue(wait_until(lambda: trig.get_status()["last_write_ok"] is False))
        self.assertIsNone(trig.get_status()["confirmed_output"])

    def test_refresh_resyncs_without_flooding(self) -> None:
        trig = self.started(refresh_interval=0.2)
        for _ in range(3):
            trig.process_tracked_balls(balls(5))
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1))
        self.plc.registers[0] = 0     # external overwrite without a link break
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1, timeout=2.0), "refresh did not re-assert")
        start = len(self.plc.write_history)
        time.sleep(1.0)
        self.assertLessEqual(len(self.plc.write_history) - start, 7, "refresh must be rate limited")

    def test_safe_state_written_on_stop(self) -> None:
        trig = self.started(safe_state_on_stop=True)
        for _ in range(3):
            trig.process_tracked_balls(balls(5))
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1))
        trig.stop()
        self.assertEqual(self.plc.registers.get(0), 0)
        self.assertEqual(trig.get_status()["condition_state"], "INVALID")


class TestWriteFailuresRawSocketDriver(TestWriteFailuresAndReconnect):
    """Same failure / reconnect checks through the standard-library socket driver."""
    use_raw_socket = True


class TestConditionToTriggerRawSocketDriver(TestConditionToTrigger):
    use_raw_socket = True


# =============================================================================
# Invalid inspection data, dry-run and disabled modes
# =============================================================================
class TestInvalidAndModes(_TriggerTestBase):

    def test_invalid_is_distinct_from_false_and_requests_zero(self) -> None:
        trig = self.started()
        for _ in range(3):
            trig.process_tracked_balls(balls(5))
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 1))

        st = trig.process_invalid_inspection("CAMERA_FRAMES_STALE")
        self.assertEqual(st["condition_state"], "INVALID")
        self.assertFalse(st["inspection_valid"])
        self.assertEqual(st["invalid_reason"], "CAMERA_FRAMES_STALE")
        self.assertIsNone(st["qualifying_count"], "no count is invented for invalid data")
        self.assertEqual(st["desired_output"], 0, "condition cannot be confirmed -> OFF value 0")
        self.assertTrue(wait_until(lambda: self.plc.registers.get(0) == 0))

        # valid data again: needs the full confirmation debounce before 1 is requested again
        st = trig.process_tracked_balls(balls(5))
        self.assertEqual(st["condition_state"], "FALSE")
        self.assertTrue(st["inspection_valid"])
        trig.process_tracked_balls(balls(5))
        st = trig.process_tracked_balls(balls(5))
        self.assertEqual(st["condition_state"], "TRUE")

    def test_invalid_repeated_calls_do_not_flood(self) -> None:
        trig = self.started()
        for _ in range(200):
            trig.process_invalid_inspection("INFERENCE_RESULT_STALE")
        time.sleep(0.3)
        self.assertEqual(len(self.plc.write_history), 1, "only the initial sync write")

    def test_dry_run_never_claims_a_write(self) -> None:
        trig = self.make(enable_real_writes=False)
        trig.start()
        for _ in range(3):
            st = trig.process_tracked_balls(balls(5))
        time.sleep(0.2)
        self.assertEqual(st["write_mode"], "DRY_RUN")
        self.assertEqual(st["condition_state"], "TRUE")
        self.assertIsNone(st["confirmed_output"])
        self.assertFalse(st["in_sync"])
        self.assertEqual(self.plc.connections, 0)
        self.assertFalse(trig.manual_trigger(1), "manual write must not report success without a write")
        self.assertEqual(len(self.plc.write_history), 0)

    def test_disabled_still_evaluates_condition_without_writes(self) -> None:
        trig = self.make(enabled=False)
        trig.start()
        for _ in range(3):
            st = trig.process_tracked_balls(balls(5))
        self.assertEqual(st["status"], "DISABLED")
        self.assertEqual(st["write_mode"], "DISABLED")
        self.assertEqual(st["condition_state"], "TRUE", "dashboard still sees the real condition")
        self.assertFalse(st["triggered"])
        self.assertIsNone(st["confirmed_output"])
        time.sleep(0.2)
        self.assertEqual(self.plc.connections, 0)


# =============================================================================
# Runner validity rules and telemetry built from the same authoritative status
# =============================================================================
try:
    import live_camera_app_optimized as runner_mod  # requires numpy, cv2, torch, ultralytics
    _RUNNER_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on the local environment
    runner_mod = None
    _RUNNER_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


class _FakeCamReader:
    def __init__(self) -> None:
        self.camera = object()   # not a MockCamera -> input_source HIKROBOT_GIGE


@unittest.skipIf(runner_mod is None, f"runner module not importable: {_RUNNER_IMPORT_ERROR}")
class TestRunnerInspectionValidity(unittest.TestCase):

    def make_runner(self, live: bool = True):
        r = object.__new__(runner_mod.OptimizedLiveCameraRunner)
        r.plc_trigger = PLCTrigger(enabled=True, enable_real_writes=False, calibration_file=None)
        r.plc_trigger._px_per_mm = 1.5384615384615385
        r.plc_trigger.calibrator = None
        r.max_result_age_s = 0.25
        r._last_frame_perf = None
        r.is_video_mode = not live
        r.cap = None
        r.cam_reader = _FakeCamReader() if live else None
        r.plc_status = r.plc_trigger.get_status()
        return r

    def test_validity_reasons(self) -> None:
        r = self.make_runner()
        now = 100.0
        self.assertEqual(r._inspection_invalid_reason(99.95, now), "NO_CAMERA_FRAMES")
        r._last_frame_perf = 99.99
        self.assertEqual(r._inspection_invalid_reason(0.0, now), "NO_INFERENCE_RESULT")
        self.assertIsNone(r._inspection_invalid_reason(99.95, now))
        self.assertEqual(r._inspection_invalid_reason(99.5, now), "INFERENCE_RESULT_STALE")
        r._last_frame_perf = 99.0
        self.assertEqual(r._inspection_invalid_reason(99.95, now), "CAMERA_FRAMES_STALE")
        video = self.make_runner(live=False)
        video._last_frame_perf = 99.99
        self.assertEqual(video._inspection_invalid_reason(99.95, now), "NON_LIVE_INPUT")

    def test_fresh_live_results_drive_condition(self) -> None:
        r = self.make_runner()
        r._last_frame_perf = 99.99
        for _ in range(3):
            st = r._evaluate_inspection(balls(5), 99.95, 100.0)
        self.assertEqual(st["condition_state"], "TRUE")
        self.assertEqual(st["desired_output"], 1)

    def test_stale_data_invalidates_previous_true(self) -> None:
        r = self.make_runner()
        r._last_frame_perf = 99.99
        for _ in range(3):
            r.plc_status = r._evaluate_inspection(balls(5), 99.95, 100.0)
        self.assertEqual(r.plc_status["condition_state"], "TRUE")
        # no new frames / results for 1 s
        st = r._refresh_inspection_validity(99.95, 101.0)
        self.assertEqual(st["condition_state"], "INVALID")
        self.assertEqual(st["desired_output"], 0, "an old 1 is never kept as the current condition")
        self.assertIsNone(st["count"])

    def test_non_live_input_never_drives_condition(self) -> None:
        r = self.make_runner(live=False)
        r._last_frame_perf = 99.99
        for _ in range(5):
            st = r._evaluate_inspection(balls(6), 99.95, 100.0)
        self.assertEqual(st["condition_state"], "INVALID")
        self.assertEqual(st["invalid_reason"], "NON_LIVE_INPUT")
        self.assertEqual(st["qualifying_count"], 6, "counts from the model are still reported")
        self.assertEqual(st["desired_output"], 0)

    def _snapshot(self, status, tracked):
        pub = object.__new__(runner_mod.ProductionTelemetryPublisher)
        return pub.build_snapshot(
            seq=7, timestamp=time.time(), input_source="HIKROBOT_GIGE", is_simulation=False,
            tracked_balls=tracked, plc_trigger=self.trigger, plc_status=status, cam_fps=23.0,
            disp_fps=22.0, inf_lat_ms=30.0, inf_fps=25.0, frame_age_ms=40.0, device="cuda:0",
            model_str="final_model.pt @ 512px", frame_width=2448, frame_height=2048,
            result_age_ms=40.0, camera_frame_age_ms=20.0, max_result_age_ms=250.0, detection_seq=123,
        )

    def test_snapshot_uses_authoritative_status(self) -> None:
        self.trigger = PLCTrigger(enabled=True, enable_real_writes=False, calibration_file=None)
        self.trigger._px_per_mm = 1.5384615384615385
        self.trigger.calibrator = None
        tracked = balls(5)
        for _ in range(3):
            status = self.trigger.process_tracked_balls(tracked)
        snap = self._snapshot(status, tracked)
        self.assertTrue(snap["quorum_met"])
        self.assertEqual(snap["qualifying_balls"], status["qualifying_count"])
        self.assertEqual(snap["total_balls"], 5)
        self.assertEqual(snap["inspection"]["condition_state"], "TRUE")
        self.assertTrue(snap["plc"]["computed_trigger_condition"])
        self.assertEqual(snap["plc"]["desired_output"], 1)
        self.assertIsNone(snap["plc"]["last_acknowledged_plc_write"], "dry-run: nothing acknowledged")
        self.assertEqual(snap["plc"]["write_mode"], "DRY_RUN")
        self.assertTrue(snap["plc"]["simulation_mode"])
        self.assertEqual(sum(1 for b in snap["balls"] if b["qualifies"]), snap["qualifying_balls"])

        invalid = self.trigger.process_invalid_inspection("CAMERA_FRAMES_STALE")
        snap = self._snapshot(invalid, [])
        self.assertFalse(snap["quorum_met"])
        self.assertIsNone(snap["total_balls"])
        self.assertIsNone(snap["qualifying_balls"])
        self.assertEqual(snap["balls"], [])
        self.assertEqual(snap["inspection"]["condition_state"], "INVALID")
        self.assertEqual(snap["inspection"]["invalid_reason"], "CAMERA_FRAMES_STALE")
        self.assertEqual(snap["plc"]["desired_output"], 0)

        # The backend schema must accept the snapshot (validated when pydantic is available)
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "gunny_backend_schemas", os.path.join(ROOT_DIR, "dashboard", "backend", "app", "schemas.py"))
            schemas = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(schemas)  # type: ignore[union-attr]
        except ImportError as exc:
            self.skipTest(f"pydantic not available for schema validation: {exc}")
        model = schemas.TelemetryResponseSchema.model_validate(snap)
        self.assertEqual(model.inspection.condition_state, "INVALID")
        self.assertIsNone(model.total_balls)


if __name__ == "__main__":
    unittest.main()
