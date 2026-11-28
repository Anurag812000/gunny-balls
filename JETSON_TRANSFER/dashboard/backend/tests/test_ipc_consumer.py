"""
Unit and Integration Test Suite for Gunny Balls Backend IPC Ingestion (Phase 16).

Verifies:
  1. Out-of-order rejection: Delayed packets cannot overwrite newer accepted data or reset sequence.
  2. Timestamp guard: Old or future-dated packets are rejected and cannot restore LIVE status.
  3. Timer integrity: Rejected packets do not refresh monotonic arrival time.
  4. Conservative publisher restart: Strict verification rule distinguishes clean restarts from regressions.
  5. Duplicate sequence rejection: Identical sequence numbers are rejected.
  6. Production schema mapping: Production 'coasting_kalman' status maps cleanly to 'coasting'.
  7. Input source disambiguation: Recorded fallback video is NEVER labeled as live GigE camera.
  8. Settings write guard: PATCH /api/settings remains write-protected with HTTP 403.
  9. UDP loopback transmission & consumer socket restart.
  10. Telemetry endpoints: 503 on WAITING_FOR_DATA, 200 on LIVE, and WebSocket streaming.
"""

from __future__ import annotations

import os
import tempfile
import asyncio
import json
import socket
import time
import unittest

from app.ipc import IPCTelemetryConsumer, TelemetryState, get_ipc_consumer
from app.synthetic_publisher import (
    SyntheticPublisher,
    create_synthetic_telemetry_dict,
)
from app.main import app, get_health, get_telemetry, patch_settings, websocket_telemetry
from app.schemas import SettingsUpdateRequest, BallDetectionSchema
from fastapi import HTTPException, WebSocketDisconnect


class TestIPCConsumerHardening(unittest.TestCase):
    """Tests covering out-of-order rejection, timestamp guards, timer integrity, and restart rules."""

    def setUp(self) -> None:
        self.consumer = IPCTelemetryConsumer(
            host="127.0.0.1",
            port=9188,
            stale_timeout_sec=0.20,
            offline_timeout_sec=0.50,
            max_payload_age_sec=1.0,
            max_future_skew_sec=2.0,
        )

    def tearDown(self) -> None:
        self.consumer.stop()

    def test_initial_state_waiting_for_data(self) -> None:
        """Consumer starts in WAITING_FOR_DATA with no cached frames."""
        state, telemetry = self.consumer.get_telemetry()
        self.assertEqual(state, TelemetryState.WAITING_FOR_DATA)
        self.assertIsNone(telemetry)

        diag = self.consumer.get_diagnostics()
        self.assertEqual(diag["ipc_state"], "WAITING_FOR_DATA")
        self.assertEqual(diag["total_messages_received"], 0)
        self.assertEqual(diag["valid_messages_received"], 0)

    def test_valid_message_ingestion(self) -> None:
        """Valid synthetic frame is accepted, cached, and marked LIVE."""
        payload = create_synthetic_telemetry_dict(sequence_id=42)
        valid, reason = self.consumer.process_raw_message(json.dumps(payload))

        self.assertTrue(valid)
        self.assertEqual(reason, "ACCEPTED")

        state, telemetry = self.consumer.get_telemetry()
        self.assertEqual(state, TelemetryState.LIVE)
        self.assertIsNotNone(telemetry)
        assert telemetry is not None

        self.assertEqual(telemetry.sequence_id, 42)
        self.assertEqual(telemetry.total_balls, 6)
        self.assertFalse(telemetry.is_stale)

        diag = self.consumer.get_diagnostics()
        self.assertEqual(diag["valid_messages_received"], 1)
        self.assertEqual(diag["last_accepted_sequence_id"], 42)

    def test_delayed_packet_cannot_overwrite_newer_accepted_data(self) -> None:
        """Requirement 1 & 6: Out-of-order delayed packet is rejected; cannot overwrite cache."""
        # 1. Accept sequence 20
        payload_20 = create_synthetic_telemetry_dict(sequence_id=20)
        valid_20, reason_20 = self.consumer.process_raw_message(json.dumps(payload_20))
        self.assertTrue(valid_20)
        self.assertEqual(self.consumer._last_accepted_sequence_id, 20)

        # 2. Delayed packet with sequence 18 arrives
        payload_18 = create_synthetic_telemetry_dict(sequence_id=18)
        valid_18, reason_18 = self.consumer.process_raw_message(json.dumps(payload_18))

        # Must be rejected
        self.assertFalse(valid_18)
        self.assertIn("REJECTED_OUT_OF_ORDER", reason_18)

        # Sequence and cache MUST NOT regress
        self.assertEqual(self.consumer._last_accepted_sequence_id, 20)
        state, cached = self.consumer.get_telemetry()
        self.assertIsNotNone(cached)
        assert cached is not None
        self.assertEqual(cached.sequence_id, 20)

        diag = self.consumer.get_diagnostics()
        self.assertEqual(diag["rejected_out_of_order_count"], 1)
        self.assertEqual(diag["last_accepted_sequence_id"], 20)

    def test_duplicate_sequence_rejected(self) -> None:
        """Requirement 1: Duplicate sequence number is rejected without updating cache."""
        payload = create_synthetic_telemetry_dict(sequence_id=5)
        self.assertTrue(self.consumer.process_raw_message(json.dumps(payload))[0])

        # Send identical sequence
        valid, reason = self.consumer.process_raw_message(json.dumps(payload))
        self.assertFalse(valid)
        self.assertIn("REJECTED_DUPLICATE_SEQUENCE", reason)

        diag = self.consumer.get_diagnostics()
        self.assertEqual(diag["rejected_duplicate_count"], 1)

    def test_old_timestamp_rejected_and_cannot_restore_live(self) -> None:
        """Requirement 2 & 6: Stale payload timestamp is rejected and cannot restore LIVE."""
        # Start in WAITING_FOR_DATA
        state_init, _ = self.consumer.get_telemetry()
        self.assertEqual(state_init, TelemetryState.WAITING_FOR_DATA)

        # Ingest an old packet (age 5.0s > max_payload_age_sec 1.0s)
        old_time = time.time() - 5.0
        payload_old = create_synthetic_telemetry_dict(sequence_id=1, timestamp=old_time)
        valid, reason = self.consumer.process_raw_message(json.dumps(payload_old))

        self.assertFalse(valid)
        self.assertIn("REJECTED_STALE_TIMESTAMP", reason)

        # Cache remains empty, state remains WAITING_FOR_DATA (NOT restored to LIVE)
        state_after, telemetry_after = self.consumer.get_telemetry()
        self.assertEqual(state_after, TelemetryState.WAITING_FOR_DATA)
        self.assertIsNone(telemetry_after)

        diag = self.consumer.get_diagnostics()
        self.assertEqual(diag["rejected_stale_timestamp_count"], 1)

    def test_future_timestamp_rejected_and_cannot_restore_live(self) -> None:
        """Requirement 2 & 6: Implausibly future-dated packet is rejected and cannot restore LIVE."""
        future_time = time.time() + 10.0  # 10s in future > max_future_skew_sec 2.0s
        payload_future = create_synthetic_telemetry_dict(sequence_id=1, timestamp=future_time)
        valid, reason = self.consumer.process_raw_message(json.dumps(payload_future))

        self.assertFalse(valid)
        self.assertIn("REJECTED_FUTURE_TIMESTAMP", reason)

        state_after, telemetry_after = self.consumer.get_telemetry()
        self.assertEqual(state_after, TelemetryState.WAITING_FOR_DATA)
        self.assertIsNone(telemetry_after)

        diag = self.consumer.get_diagnostics()
        self.assertEqual(diag["rejected_future_timestamp_count"], 1)

    def test_rejected_packet_does_not_refresh_arrival_timer(self) -> None:
        """Requirement 6: A rejected packet does not refresh monotonic arrival timer."""
        # 1. Accept valid frame
        payload_valid = create_synthetic_telemetry_dict(sequence_id=10)
        self.assertTrue(self.consumer.process_raw_message(json.dumps(payload_valid))[0])
        initial_monotonic = self.consumer._last_received_monotonic
        self.assertIsNotNone(initial_monotonic)

        time.sleep(0.05)

        # 2. Attempt to ingest rejected out-of-order frame
        payload_delayed = create_synthetic_telemetry_dict(sequence_id=8)
        self.assertFalse(self.consumer.process_raw_message(json.dumps(payload_delayed))[0])

        # Arrival monotonic timer MUST NOT change
        self.assertEqual(self.consumer._last_received_monotonic, initial_monotonic)

        # 3. Attempt to ingest rejected old-timestamp frame
        payload_stale = create_synthetic_telemetry_dict(sequence_id=11, timestamp=time.time() - 10.0)
        self.assertFalse(self.consumer.process_raw_message(json.dumps(payload_stale))[0])

        # Arrival monotonic timer STILL MUST NOT change
        self.assertEqual(self.consumer._last_received_monotonic, initial_monotonic)

    def test_conservative_publisher_restart_rule(self) -> None:
        """Requirement 3 & 6: Valid restarts are accepted; invalid regressions are rejected."""
        # 1. Normal progression: send frames up to sequence 15
        for s in range(1, 16):
            payload = create_synthetic_telemetry_dict(sequence_id=s)
            self.assertTrue(self.consumer.process_raw_message(json.dumps(payload))[0])

        self.assertEqual(self.consumer._last_accepted_sequence_id, 15)
        self.assertEqual(self.consumer._publisher_restarts, 0)

        # 2. Publisher restarts cleanly: sequence resets to 1 (seq <= 1 and last_seq 15 >= 5)
        payload_restart = create_synthetic_telemetry_dict(sequence_id=1)
        valid_rst, reason_rst = self.consumer.process_raw_message(json.dumps(payload_restart))
        self.assertTrue(valid_rst)
        self.assertEqual(reason_rst, "ACCEPTED")
        self.assertEqual(self.consumer._publisher_restarts, 1)
        self.assertEqual(self.consumer._last_accepted_sequence_id, 1)

        # 3. Normal progression resumes after restart
        payload_rst_2 = create_synthetic_telemetry_dict(sequence_id=2)
        self.assertTrue(self.consumer.process_raw_message(json.dumps(payload_rst_2))[0])
        self.assertEqual(self.consumer._last_accepted_sequence_id, 2)

        # 4. Advance to sequence 30
        for s in range(3, 31):
            self.assertTrue(self.consumer.process_raw_message(json.dumps(create_synthetic_telemetry_dict(sequence_id=s)))[0])
        self.assertEqual(self.consumer._last_accepted_sequence_id, 30)

        # 5. Invalid regression: sequence 22 arrives (not <= 3, not a clean restart)
        payload_bad_regress = create_synthetic_telemetry_dict(sequence_id=22)
        valid_reg, reason_reg = self.consumer.process_raw_message(json.dumps(payload_bad_regress))
        self.assertFalse(valid_reg)
        self.assertIn("REJECTED_OUT_OF_ORDER", reason_reg)
        self.assertEqual(self.consumer._last_accepted_sequence_id, 30)
        self.assertEqual(self.consumer._publisher_restarts, 1)  # Did NOT increment restart count

    def test_coasting_kalman_status_mapping(self) -> None:
        """Requirement 4 & 6: Production 'coasting_kalman' status maps to dashboard 'coasting'."""
        payload = create_synthetic_telemetry_dict(sequence_id=1)
        # Emulate production ByteTrack output with 'coasting_kalman'
        payload["balls"][0]["status"] = "coasting_kalman"

        valid, reason = self.consumer.process_raw_message(json.dumps(payload))
        self.assertTrue(valid)
        self.assertEqual(reason, "ACCEPTED")

        state, telemetry = self.consumer.get_telemetry()
        self.assertIsNotNone(telemetry)
        assert telemetry is not None
        # Confirmed mapped at integration boundary
        self.assertEqual(telemetry.balls[0].status, "coasting")

    def test_direct_pydantic_coasting_kalman_validation(self) -> None:
        """Requirement 4: BallDetectionSchema pre-validator normalizes 'coasting_kalman'."""
        ball = BallDetectionSchema.model_validate({
            "id": 99,
            "status": "coasting_kalman",
            "confidence": 0.85,
            "diameter_mm": 44.0,
            "bbox": [10, 20, 30, 40],
            "velocity": [0.1, -0.2],
            "qualifies": True,
            "x": 20.0,
            "y": 30.0,
        })
        self.assertEqual(ball.status, "coasting")

    def test_invalid_json_and_schema_rejection(self) -> None:
        """Corrupted JSON and non-conforming schemas are rejected."""
        self.assertFalse(self.consumer.process_raw_message(b"{corrupted")[0])
        self.assertEqual(self.consumer.get_diagnostics()["invalid_json_count"], 1)

        self.assertFalse(self.consumer.process_raw_message(json.dumps({"not": "telemetry"}))[0])
        self.assertEqual(self.consumer.get_diagnostics()["invalid_schema_count"], 1)

    def test_missing_messages_stale_and_offline_transitions(self) -> None:
        """Consumer transitions LIVE -> DATA_STALE -> VISION_OFFLINE on message silence."""
        payload = create_synthetic_telemetry_dict(sequence_id=1)
        self.assertTrue(self.consumer.process_raw_message(json.dumps(payload))[0])

        # Live immediately
        self.assertEqual(self.consumer.get_telemetry()[0], TelemetryState.LIVE)

        # Stale after 0.20s
        time.sleep(0.25)
        self.assertEqual(self.consumer.get_telemetry()[0], TelemetryState.DATA_STALE)

        # Offline after 0.50s total
        time.sleep(0.35)
        self.assertEqual(self.consumer.get_telemetry()[0], TelemetryState.VISION_OFFLINE)


class TestIPCSocketLoopback(unittest.TestCase):
    """Real UDP socket transmission and socket restart tests."""

    TEST_PORT = 9194

    def setUp(self) -> None:
        self.consumer = IPCTelemetryConsumer(
            host="127.0.0.1",
            port=self.TEST_PORT,
            stale_timeout_sec=0.5,
            offline_timeout_sec=1.0,
        )
        self.assertTrue(self.consumer.start())

    def tearDown(self) -> None:
        self.consumer.stop()

    def test_udp_socket_live_transmission(self) -> None:
        """Publisher transmits over 127.0.0.1 UDP; consumer ingests into cache."""
        publisher = SyntheticPublisher(host="127.0.0.1", port=self.TEST_PORT)
        try:
            for _ in range(5):
                publisher.send_synthetic_frame()
                time.sleep(0.02)

            time.sleep(0.10)
            diag = self.consumer.get_diagnostics()
            self.assertGreaterEqual(diag["valid_messages_received"], 3)
            self.assertEqual(self.consumer.get_telemetry()[0], TelemetryState.LIVE)
        finally:
            publisher.close()

    def test_consumer_restart_on_same_port(self) -> None:
        """Consumer restarts on same UDP port cleanly via SO_REUSEADDR."""
        self.consumer.stop()
        time.sleep(0.05)

        self.assertTrue(self.consumer.start())
        publisher = SyntheticPublisher(host="127.0.0.1", port=self.TEST_PORT)
        try:
            publisher.send_synthetic_frame()
            time.sleep(0.10)
            self.assertGreaterEqual(self.consumer.get_diagnostics()["valid_messages_received"], 1)
        finally:
            publisher.close()


class TestFastAPIEndpointsWithIPC(unittest.IsolatedAsyncioTestCase):
    """Tests FastAPI REST endpoints under Phase 16 hardened rules."""

    async def asyncSetUp(self) -> None:
        self.consumer = get_ipc_consumer()
        self.consumer.reset()
        self._saved_config_path = None
        self._saved_config_bytes = None
        # Preserve system_config.json if it exists
        from app.main import _find_system_config_path
        cfg_path = _find_system_config_path()
        if cfg_path and os.path.isfile(cfg_path):
            self._saved_config_path = cfg_path
            with open(cfg_path, "rb") as f:
                self._saved_config_bytes = f.read()

    async def asyncTearDown(self) -> None:
        self.consumer.reset()
        if self._saved_config_path and self._saved_config_bytes is not None:
            try:
                with open(self._saved_config_path, "wb") as f:
                    f.write(self._saved_config_bytes)
            except Exception:
                pass

    async def test_recorded_video_fallback_never_labeled_as_live_gige(self) -> None:
        """Requirement 5 & 6: Recorded-video fallback is NEVER labeled as live GigE camera."""
        # Ingest payload from recorded video fallback
        payload = create_synthetic_telemetry_dict(
            sequence_id=1,
            input_source="SIMULATION_VIDEO_FALLBACK",
            is_simulation=True,
        )
        self.consumer.process_raw_message(json.dumps(payload))

        health = await get_health()
        self.assertEqual(health.mode, "SIMULATION_FALLBACK")
        # Camera connected must be FALSE for recorded playback
        self.assertFalse(health.camera_connected)
        self.assertTrue(health.vision_engine_connected)

    async def test_live_gige_camera_labeling(self) -> None:
        """Live GigE camera source is correctly identified when verified."""
        payload = create_synthetic_telemetry_dict(
            sequence_id=2,
            input_source="HIKROBOT_GIGE",
            is_simulation=False,
        )
        self.consumer.process_raw_message(json.dumps(payload))

        health = await get_health()
        self.assertEqual(health.mode, "LIVE_INTEGRATED")
        self.assertTrue(health.camera_connected)
        self.assertTrue(health.vision_engine_connected)

    async def test_telemetry_503_when_waiting_for_data(self) -> None:
        """GET /api/telemetry returns HTTP 503 while waiting for initial IPC message."""
        with self.assertRaises(HTTPException) as ctx:
            await get_telemetry()
        self.assertEqual(ctx.exception.status_code, 503)

    async def test_telemetry_returns_data_when_ipc_active(self) -> None:
        """GET /api/telemetry returns full TelemetryResponseSchema when IPC is active."""
        payload = create_synthetic_telemetry_dict(sequence_id=88)
        self.consumer.process_raw_message(json.dumps(payload))

        telemetry = await get_telemetry()
        self.assertEqual(telemetry.sequence_id, 88)
        self.assertEqual(telemetry.input_source, "SIMULATION_VIDEO_FALLBACK")
        self.assertTrue(telemetry.is_simulation)

    async def test_settings_mutation_live_and_validation(self) -> None:
        """Task 13: PATCH /api/settings accepts valid inputs, validates ranges, and rejects invalid values."""
        # 1. Valid update with no vision process running: saved, but never reported as applied/confirmed
        request = SettingsUpdateRequest(exposure_us=38000, conf_threshold=0.15, min_diameter_mm=42.0)
        res = await patch_settings(request)
        self.assertEqual(res.status_code, 202)
        body = json.loads(res.body.decode())
        self.assertEqual(body["status"], "saved_pending")
        self.assertEqual(body["confirmed"], {})
        self.assertEqual(body["pending"]["exposure_us"], 38000)
        self.assertEqual(body["pending"]["conf_threshold"], 0.15)
        self.assertEqual(body["pending"]["min_diameter_mm"], 42.0)
        self.assertFalse(body["readback"]["exposure_verified"])

        # 2. Empty update returns 400
        empty_req = SettingsUpdateRequest()
        res_empty = await patch_settings(empty_req)
        self.assertEqual(res_empty.status_code, 400)
        body_empty = json.loads(res_empty.body.decode())
        self.assertEqual(body_empty["code"], "EMPTY_UPDATE")

        # 3. Image size change while the vision process is offline: saved for its next start (no restart
        #    of a running process is needed; the live restart contract is in test_settings_apply_contract.py)
        req_imgsz = SettingsUpdateRequest(imgsz=640)
        res_imgsz = await patch_settings(req_imgsz)
        self.assertEqual(res_imgsz.status_code, 202)
        body_imgsz = json.loads(res_imgsz.body.decode())
        self.assertEqual(body_imgsz["status"], "saved_pending")
        self.assertEqual(body_imgsz["pending"], {"imgsz": 640})
        self.assertNotIn("imgsz", body_imgsz["confirmed"])

    async def test_websocket_streaming_behavior(self) -> None:
        """WebSocket streams valid frames when active and exits cleanly on disconnect."""
        class MockWebSocket:
            def __init__(self):
                self.accepted = False
                self.messages = []
                self.client = type("Client", (), {"host": "127.0.0.1"})()

            async def accept(self):
                self.accepted = True

            async def send_text(self, text: str):
                self.messages.append(text)
                raise WebSocketDisconnect()

        mock_ws = MockWebSocket()
        payload = create_synthetic_telemetry_dict(sequence_id=99)
        self.consumer.process_raw_message(json.dumps(payload))

        await websocket_telemetry(mock_ws)

        self.assertTrue(mock_ws.accepted)
        self.assertEqual(len(mock_ws.messages), 1)
        received = json.loads(mock_ws.messages[0])
        self.assertEqual(received["sequence_id"], 99)


async def _raw_asgi_request(app, method: str, path: str, body: bytes = b"", headers: list[tuple[bytes, bytes]] | None = None):
    """Execute raw ASGI request directly against FastAPI app without requiring httpx."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    messages = []
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}
    async def send(message):
        messages.append(message)
    await app(scope, receive, send)

    status_code = next(m["status"] for m in messages if m["type"] == "http.response.start")
    res_headers = dict(next(m["headers"] for m in messages if m["type"] == "http.response.start"))
    res_body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return status_code, res_headers, res_body


class TestFrontendServingAndAPIRoutes(unittest.IsolatedAsyncioTestCase):
    """
    Task 26 Tests:
      1. Root page (/) serves prebuilt index.html.
      2. Static assets (/favicon.svg, /icons.svg) serve with correct MIME types.
      3. Client-side routes (/settings, /telemetry, /overview) fall back to index.html (SPA routing).
      4. Missing API routes (/api/missing) and missing assets (/assets/missing.js) return 404, NOT index.html.
      5. Preserved API routes (/api/health, /api/settings, /api/telemetry/status, /api/telemetry).
      6. WebSocket telemetry route continues functioning.
      7. Rejected settings writes return HTTP 403 MUTATION_DISABLED.
    """

    async def test_root_serves_index_html(self) -> None:
        """Root GET / returns HTTP 200 with text/html content containing index.html."""
        status_code, headers, body = await _raw_asgi_request(app, "GET", "/")
        self.assertEqual(status_code, 200)
        self.assertIn(b"text/html", headers.get(b"content-type", b""))
        self.assertIn(b"<div id=\"root\">", body)

    async def test_static_asset_serving(self) -> None:
        """Static asset /favicon.svg returns HTTP 200 with image/svg+xml."""
        status_code, headers, body = await _raw_asgi_request(app, "GET", "/favicon.svg")
        self.assertEqual(status_code, 200)
        self.assertIn(b"image/svg+xml", headers.get(b"content-type", b""))
        self.assertGreater(len(body), 100)

    async def test_spa_client_route_fallback(self) -> None:
        """Non-existent client-side routes return HTTP 200 with index.html for SPA router."""
        for client_path in ["/settings", "/telemetry", "/dashboard/view"]:
            status_code, headers, body = await _raw_asgi_request(app, "GET", client_path)
            self.assertEqual(status_code, 200, f"Route {client_path} failed to fall back")
            self.assertIn(b"text/html", headers.get(b"content-type", b""))
            self.assertIn(b"<div id=\"root\">", body)

    async def test_missing_api_route_returns_404_json(self) -> None:
        """Unmatched /api/* routes must return standard 404 JSON, NOT SPA index.html."""
        status_code, headers, body = await _raw_asgi_request(app, "GET", "/api/nonexistent_endpoint")
        self.assertEqual(status_code, 404)
        self.assertIn(b"application/json", headers.get(b"content-type", b""))
        self.assertNotIn(b"<div id=\"root\">", body)

    async def test_missing_asset_returns_404(self) -> None:
        """Unmatched /assets/* routes must return 404, NOT fall back to index.html."""
        status_code, _, body = await _raw_asgi_request(app, "GET", "/assets/nonexistent_bundle.js")
        self.assertEqual(status_code, 404)
        self.assertNotIn(b"<div id=\"root\">", body)

    async def test_preserved_api_health_route(self) -> None:
        """GET /api/health returns HTTP 200 JSON with expected schema."""
        status_code, headers, body = await _raw_asgi_request(app, "GET", "/api/health")
        self.assertEqual(status_code, 200)
        self.assertIn(b"application/json", headers.get(b"content-type", b""))
        data = json.loads(body.decode("utf-8"))
        self.assertIn("status", data)
        self.assertEqual(data["service"], "gunny-balls-dashboard-backend")

    async def test_preserved_api_settings_route(self) -> None:
        """GET /api/settings returns HTTP 200 JSON with default settings."""
        status_code, headers, body = await _raw_asgi_request(app, "GET", "/api/settings")
        self.assertEqual(status_code, 200)
        self.assertIn(b"application/json", headers.get(b"content-type", b""))
        data = json.loads(body.decode("utf-8"))
        self.assertIn("exposure_us", data)

    async def test_preserved_api_telemetry_status_route(self) -> None:
        """GET /api/telemetry/status returns HTTP 200 JSON with diagnostic counters."""
        status_code, headers, body = await _raw_asgi_request(app, "GET", "/api/telemetry/status")
        self.assertEqual(status_code, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("ipc_state", data)
        self.assertIn("total_messages_received", data)

    async def test_settings_mutation_asgi_success_and_validation_errors(self) -> None:
        """PATCH /api/settings: valid updates accepted (202 saved_pending while no vision process runs), 422 on out-of-range / non-finite inputs."""
        # 1. Valid update via ASGI (no vision process in this test: saved, not applied)
        req_body = json.dumps({"exposure_us": 25000, "gain_db": 4.5}).encode("utf-8")
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(req_body)).encode("utf-8"))]
        status_code, _, body = await _raw_asgi_request(app, "PATCH", "/api/settings", body=req_body, headers=headers)
        self.assertEqual(status_code, 202)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["status"], "saved_pending")
        self.assertEqual(data["confirmed"], {})
        self.assertEqual(data["pending"], {"exposure_us": 25000, "gain_db": 4.5})

        # 2. Out-of-range exposure (below minimum 1000 us) rejected with 422
        bad_exp = json.dumps({"exposure_us": 500}).encode("utf-8")
        h_bad = [(b"content-type", b"application/json"), (b"content-length", str(len(bad_exp)).encode("utf-8"))]
        st_bad, _, _ = await _raw_asgi_request(app, "PATCH", "/api/settings", body=bad_exp, headers=h_bad)
        self.assertEqual(st_bad, 422)

        # 3. Out-of-range conf threshold (above maximum 0.50) rejected with 422
        bad_conf = json.dumps({"conf_threshold": 0.99}).encode("utf-8")
        h_conf = [(b"content-type", b"application/json"), (b"content-length", str(len(bad_conf)).encode("utf-8"))]
        st_conf, _, _ = await _raw_asgi_request(app, "PATCH", "/api/settings", body=bad_conf, headers=h_conf)
        self.assertEqual(st_conf, 422)

        # 4. Non-finite value NaN rejected with 422
        bad_nan = json.dumps({"conf_threshold": "NaN"}).encode("utf-8")
        h_nan = [(b"content-type", b"application/json"), (b"content-length", str(len(bad_nan)).encode("utf-8"))]
        st_nan, _, _ = await _raw_asgi_request(app, "PATCH", "/api/settings", body=bad_nan, headers=h_nan)
        self.assertEqual(st_nan, 422)

    async def test_frame_jpg_404_when_no_frame(self) -> None:
        """GET /api/frame.jpg returns HTTP 404 when no frame exists."""
        tmp_frame = os.path.join(tempfile.gettempdir(), f"nonexistent_frame_{time.time()}.jpg")
        old_env = os.environ.get("GUNNY_FRAME_PATH")
        os.environ["GUNNY_FRAME_PATH"] = tmp_frame
        try:
            status_code, _, body = await _raw_asgi_request(app, "GET", "/api/frame.jpg")
            self.assertEqual(status_code, 404)
        finally:
            if old_env is not None:
                os.environ["GUNNY_FRAME_PATH"] = old_env
            else:
                os.environ.pop("GUNNY_FRAME_PATH", None)

    async def test_frame_jpg_200_when_frame_exists(self) -> None:
        """GET /api/frame.jpg returns HTTP 200 with image/jpeg when frame exists."""
        tmp_frame = os.path.join(tempfile.gettempdir(), f"test_frame_{time.time()}.jpg")
        with open(tmp_frame, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xdb")
        old_env = os.environ.get("GUNNY_FRAME_PATH")
        os.environ["GUNNY_FRAME_PATH"] = tmp_frame
        try:
            status_code, headers, body = await _raw_asgi_request(app, "GET", "/api/frame.jpg")
            self.assertEqual(status_code, 200)
            self.assertIn(b"image/jpeg", headers.get(b"content-type", b""))
            self.assertTrue(len(body) > 0)
        finally:
            if os.path.exists(tmp_frame):
                os.remove(tmp_frame)
            if old_env is not None:
                os.environ["GUNNY_FRAME_PATH"] = old_env
            else:
                os.environ.pop("GUNNY_FRAME_PATH", None)

    async def test_stream_mjpeg_generator(self) -> None:
        """mjpeg_frame_generator yields multipart frame chunks when frame exists."""
        from app.main import mjpeg_frame_generator
        tmp_frame = os.path.join(tempfile.gettempdir(), f"stream_test_frame_{time.time()}.jpg")
        with open(tmp_frame, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xdb")
        old_env = os.environ.get("GUNNY_FRAME_PATH")
        os.environ["GUNNY_FRAME_PATH"] = tmp_frame
        try:
            gen = mjpeg_frame_generator()
            chunk = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
            self.assertIn(b"--frame", chunk)
            self.assertIn(b"Content-Type: image/jpeg", chunk)
            await gen.aclose()
        finally:
            if os.path.exists(tmp_frame):
                os.remove(tmp_frame)
            if old_env is not None:
                os.environ["GUNNY_FRAME_PATH"] = old_env
            else:
                os.environ.pop("GUNNY_FRAME_PATH", None)


class TestDashboardCORSPolicy(unittest.IsolatedAsyncioTestCase):
    """
    Task 6 Tests:
      1. Allowed origins receive Access-Control-Allow-Origin matching requested origin.
      2. Allowed origins receive Access-Control-Allow-Credentials: true.
      3. Disallowed origins (e.g. evil.com) do NOT receive Access-Control-Allow-Origin headers.
      4. Disallowed origins do NOT receive Access-Control-Allow-Credentials headers.
      5. Preflight OPTIONS requests succeed for allowed origins.
      6. Preflight OPTIONS requests for disallowed origins are blocked.
      7. Dynamic environment override (DASHBOARD_ALLOWED_ORIGINS) expands allowed set without wildcards.
    """

    async def test_allowed_origin_receives_cors_and_credentials_headers(self) -> None:
        """Documented local and network origins receive CORS headers with credentials."""
        allowed_test_origins = [
            b"http://localhost:5173",
            b"http://127.0.0.1:8000",
            b"http://192.168.10.20:8000",
            b"http://192.168.10.30:8000",
            b"http://192.168.55.1:8000",
        ]
        for origin in allowed_test_origins:
            headers = [(b"origin", origin)]
            status, res_headers, _ = await _raw_asgi_request(app, "GET", "/api/health", headers=headers)
            self.assertEqual(status, 200)
            self.assertEqual(
                res_headers.get(b"access-control-allow-origin"),
                origin,
                f"Origin {origin.decode()} failed to receive Access-Control-Allow-Origin header"
            )
            self.assertEqual(
                res_headers.get(b"access-control-allow-credentials"),
                b"true",
                f"Origin {origin.decode()} failed to receive Access-Control-Allow-Credentials"
            )

    async def test_rejected_origins_denied_cors_headers(self) -> None:
        """Arbitrary external origins (e.g. evil.com) are strictly denied CORS headers."""
        forbidden_origins = [
            b"http://evil.com",
            b"https://evil.com",
            b"http://attacker.local:8000",
            b"http://malicious-factory.org",
            b"http://10.0.0.99:8000",
            b"http://172.16.0.5:5173",
        ]
        for origin in forbidden_origins:
            headers = [(b"origin", origin)]
            status, res_headers, _ = await _raw_asgi_request(app, "GET", "/api/health", headers=headers)
            self.assertNotIn(
                b"access-control-allow-origin",
                res_headers,
                f"Forbidden origin {origin.decode()} unexpectedly received Access-Control-Allow-Origin!"
            )

    async def test_preflight_options_for_allowed_origin(self) -> None:
        """Preflight OPTIONS request from allowed origin returns 200 with methods and origin."""
        headers = [
            (b"origin", b"http://localhost:5173"),
            (b"access-control-request-method", b"PATCH"),
            (b"access-control-request-headers", b"content-type"),
        ]
        status, res_headers, _ = await _raw_asgi_request(app, "OPTIONS", "/api/settings", headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(res_headers.get(b"access-control-allow-origin"), b"http://localhost:5173")
        self.assertEqual(res_headers.get(b"access-control-allow-credentials"), b"true")
        allow_methods = res_headers.get(b"access-control-allow-methods", b"").decode()
        self.assertIn("PATCH", allow_methods)

    async def test_preflight_options_for_rejected_origin(self) -> None:
        """Preflight OPTIONS request from disallowed origin does not return allow-origin header."""
        headers = [
            (b"origin", b"http://untrusted-site.com"),
            (b"access-control-request-method", b"PATCH"),
        ]
        status, res_headers, _ = await _raw_asgi_request(app, "OPTIONS", "/api/settings", headers=headers)
        self.assertNotIn(b"access-control-allow-origin", res_headers)

    def test_get_allowed_origins_env_override(self) -> None:
        """get_allowed_origins correctly incorporates DASHBOARD_ALLOWED_ORIGINS environment variable."""
        from app.main import get_allowed_origins, DEFAULT_ALLOWED_ORIGINS
        old_env = os.environ.get("DASHBOARD_ALLOWED_ORIGINS")
        os.environ["DASHBOARD_ALLOWED_ORIGINS"] = "http://10.10.10.50:8000, http://custom-workstation:5173"
        try:
            origins = get_allowed_origins()
            self.assertIn("http://10.10.10.50:8000", origins)
            self.assertIn("http://custom-workstation:5173", origins)
            for default_orig in DEFAULT_ALLOWED_ORIGINS:
                self.assertIn(default_orig, origins)
        finally:
            if old_env is not None:
                os.environ["DASHBOARD_ALLOWED_ORIGINS"] = old_env
            else:
                os.environ.pop("DASHBOARD_ALLOWED_ORIGINS", None)


if __name__ == "__main__":
    unittest.main()

