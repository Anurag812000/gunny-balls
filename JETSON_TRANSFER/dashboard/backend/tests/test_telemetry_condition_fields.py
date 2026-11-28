"""
Telemetry contract tests for the authoritative condition / PLC confirmation fields.

Verifies:
  1. New payloads (inspection block, nullable counts, PLC confirmation fields) are accepted.
  2. INVALID inspections with null counts are accepted and stay null (never coerced to 0).
  3. Old payloads without the new fields are still accepted (backward compatibility).
  4. A live camera with PLC writes in dry-run is NOT labelled synthetic.
  5. /api/health reports the camera as disconnected when the vision process says frames are stale.
  6. Unknown condition_state values are rejected (strict enum for the authoritative condition).
"""

from __future__ import annotations

import asyncio
import json
import time
import unittest
from unittest import mock

from app.ipc import IPCTelemetryConsumer, TelemetryState
from app.synthetic_publisher import create_synthetic_telemetry_dict
from app import main as backend_main


def live_payload(seq: int, condition: str = "TRUE", **overrides) -> dict:
    p = create_synthetic_telemetry_dict(sequence_id=seq)
    p["timestamp"] = time.time()
    p["input_source"] = "HIKROBOT_GIGE"
    p["is_simulation"] = False
    p["metrics"]["device"] = "cuda:0"
    p["plc"].update({
        "simulation_mode": True,
        "write_mode": "DRY_RUN",
        "desired_output": 1 if condition == "TRUE" else 0,
        "confirmed_output": None,
        "last_acknowledged_plc_write": None,
        "in_sync": False,
        "last_write_ok": None,
        "last_write_error": None,
        "write_failures": 0,
        "refresh_interval_sec": 1.0,
        "register_read_back_status": "NOT_POLLED_IN_LIVE_LOOP",
    })
    p["inspection"] = {
        "condition_state": condition,
        "valid": condition != "INVALID",
        "invalid_reason": None if condition != "INVALID" else "CAMERA_FRAMES_STALE",
        "result_age_ms": 40.0,
        "camera_frame_age_ms": 20.0,
        "max_result_age_ms": 250.0,
        "detection_seq": seq,
        "min_diameter_mm": 40.0,
        "required_balls": 5,
        "confirm_frames": 3,
        "rearm_frames": 3,
    }
    p["quorum_met"] = condition == "TRUE"
    p.update(overrides)
    return p


class TestTelemetryConditionFields(unittest.TestCase):

    def setUp(self) -> None:
        self.consumer = IPCTelemetryConsumer(port=0)

    def test_new_payload_accepted_with_confirmation_fields(self) -> None:
        ok, reason = self.consumer.process_raw_message(json.dumps(live_payload(1, "TRUE")))
        self.assertTrue(ok, reason)
        state, tel = self.consumer.get_telemetry()
        self.assertEqual(state, TelemetryState.LIVE)
        self.assertEqual(tel.inspection.condition_state, "TRUE")
        self.assertEqual(tel.plc.desired_output, 1)
        self.assertIsNone(tel.plc.confirmed_output)
        self.assertEqual(tel.plc.write_mode, "DRY_RUN")

    def test_invalid_inspection_with_null_counts(self) -> None:
        payload = live_payload(2, "INVALID", total_balls=None, qualifying_balls=None, balls=[])
        ok, reason = self.consumer.process_raw_message(json.dumps(payload))
        self.assertTrue(ok, reason)
        _, tel = self.consumer.get_telemetry()
        self.assertIsNone(tel.total_balls)
        self.assertIsNone(tel.qualifying_balls)
        self.assertFalse(tel.quorum_met)
        self.assertEqual(tel.inspection.invalid_reason, "CAMERA_FRAMES_STALE")
        dumped = json.loads(tel.model_dump_json())
        self.assertIsNone(dumped["total_balls"], "null counts must reach the dashboard as null, not 0")

    def test_old_payload_still_accepted(self) -> None:
        old = create_synthetic_telemetry_dict(sequence_id=3)
        old["timestamp"] = time.time()
        old.pop("inspection", None)
        ok, reason = self.consumer.process_raw_message(json.dumps(old))
        self.assertTrue(ok, reason)
        _, tel = self.consumer.get_telemetry()
        self.assertIsNone(tel.inspection)

    def test_dry_run_plc_does_not_make_live_camera_synthetic(self) -> None:
        self.assertTrue(self.consumer.process_raw_message(json.dumps(live_payload(4, "FALSE")))[0])
        diag = self.consumer.get_diagnostics()
        self.assertFalse(diag["is_synthetic"])
        self.assertEqual(diag["source_name"], "LIVE_GIGE_CAMERA")

    def test_unknown_condition_state_rejected(self) -> None:
        bad = live_payload(5, "TRUE")
        bad["inspection"]["condition_state"] = "MAYBE"
        ok, reason = self.consumer.process_raw_message(json.dumps(bad))
        self.assertFalse(ok)
        self.assertIn("SCHEMA_VALIDATION_ERROR", reason)

    def test_health_camera_disconnected_when_frames_stale(self) -> None:
        payload = live_payload(6, "INVALID", total_balls=None, qualifying_balls=None, balls=[])
        self.assertTrue(self.consumer.process_raw_message(json.dumps(payload))[0])
        with mock.patch.object(backend_main, "get_ipc_consumer", return_value=self.consumer):
            health = asyncio.run(backend_main.get_health())
        self.assertFalse(health.camera_connected)

        fresh = IPCTelemetryConsumer(port=0)
        self.assertTrue(fresh.process_raw_message(json.dumps(live_payload(7, "TRUE")))[0])
        with mock.patch.object(backend_main, "get_ipc_consumer", return_value=fresh):
            health = asyncio.run(backend_main.get_health())
        self.assertTrue(health.camera_connected)


if __name__ == "__main__":
    unittest.main()
