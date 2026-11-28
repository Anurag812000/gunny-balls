#!/usr/bin/env python3
"""
Comprehensive Automated Test Suite for Siemens S7-1200 PLC Binary Level Output
================================================================================
Target: test_plc_trigger.py
Framework: Python standard library unittest + In-Process Mock Modbus TCP Server

Coverage according to System Requirements:
  1. Binary Level Output: writes integer value 1 (ON) when condition is satisfied,
     and integer value 0 (OFF) when condition is not satisfied.
  2. Level Output Maintenance: stays 1 while condition remains satisfied; zero duplicate writes.
  3. Condition False Transition: reliably writes 0 when qualifying count falls below 5.
  4. Condition True Re-Arming: writes 1 again when condition becomes true after false.
  5. State Tracking & Duplicate Suppression: only writes when requested state changes.
  6. Failed Write Handling: never marks failed write as successfully written; retries with backoff.
  7. Safe Initial Synchronization: does not assume PLC is OFF; synchronizes initial safe state (0).
  8. Reconnection Recovery: invalidates written state on disconnect and re-synchronizes on reconnect.
  9. Strict >40 mm Qualification: balls <= 40.0 mm do not qualify; strictly >40.0 mm required.
  10. Safety Defaults: real writes and trigger disabled by default.
  11. Configuration Loading: handles UTF-8 BOM JSON files and sets correct production values.
  12. Integration Runner: initializes with PLC trigger and real writes disabled by default.

ALL TESTS RUN 100% OFFLINE ON LOCAL LOOPBACK (127.0.0.1).
NO PHYSICAL HARDWARE IS CONTACTED DURING TESTING.
"""

from __future__ import annotations

import os
import sys
import time
import socket
import struct
import threading
import unittest
from typing import Dict, List, Optional, Tuple, Any

# Add deployment paths to sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
possible_roots = [
    SCRIPT_DIR,
    os.path.join(SCRIPT_DIR, "gunny_balls_jetson_deployment"),
    os.path.join(SCRIPT_DIR, "..", "gunny_balls_jetson_deployment"),
    os.path.join(SCRIPT_DIR, "JETSON_TRANSFER", "gunny_balls_jetson_deployment"),
    os.path.join(SCRIPT_DIR, "..", "JETSON_TRANSFER", "gunny_balls_jetson_deployment"),
    os.path.join(SCRIPT_DIR, "Ganny_Ball_5_balls - Copy", "JETSON_TRANSFER", "gunny_balls_jetson_deployment"),
    os.path.join(SCRIPT_DIR, "Ganny_Ball_5_balls - Copy", "gunny_balls_jetson_deployment"),
]
for p in possible_roots:
    p_norm = os.path.normpath(p)
    if os.path.isdir(p_norm) and p_norm not in sys.path:
        sys.path.insert(0, p_norm)

from src.plc.plc_trigger import (
    PLCTrigger,
    RawSocketModbusDriver,
    FC_WRITE_SINGLE_REGISTER,
    FC_READ_HOLDING_REGISTERS,
    PLC_OUTPUT_ON,
    PLC_OUTPUT_OFF,
)
from src.utils.config_manager import get_system_config, load_json_file


# ============================================================================
# In-Process Mock Siemens S7-1200 Modbus TCP Server
# ============================================================================

class MockModbusTCPServer:
    """
    Lightweight, thread-safe in-process Modbus TCP server for isolated offline testing.
    Emulates a Siemens S7-1200 holding register table at 127.0.0.1 on an ephemeral port.
    """

    def __init__(self, mode: str = "normal", delay_sec: float = 0.0) -> None:
        self.mode = mode
        self.delay_sec = delay_sec
        self.registers: Dict[int, int] = {0: 0}
        self.write_history: List[Tuple[int, int]] = []
        self.client_connections: int = 0
        self._running = False
        self._lock = threading.Lock()

        # Bind to loopback on ephemeral OS port
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind(("127.0.0.1", 0))
        self.server_sock.listen(5)
        self.server_sock.settimeout(0.5)

        self.host, self.port = self.server_sock.getsockname()
        self._thread = threading.Thread(target=self._server_loop, daemon=True)
        self._running = True
        self._thread.start()

    def _server_loop(self) -> None:
        while self._running:
            try:
                conn, _ = self.server_sock.accept()
                with self._lock:
                    self.client_connections += 1
                t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
                t.start()
            except socket.timeout:
                continue
            except Exception:
                break

    def _handle_client(self, conn: socket.socket) -> None:
        conn.settimeout(2.0)
        try:
            while self._running:
                # Read 6-byte MBAP header prefix
                header = self._recv_exact(conn, 6)
                if not header:
                    break

                trans_id, proto_id, length = struct.unpack(">HHH", header)
                pdu_and_unit = self._recv_exact(conn, length)
                if not pdu_and_unit:
                    break

                unit_id = pdu_and_unit[0]
                function_code = pdu_and_unit[1]

                if self.delay_sec > 0:
                    time.sleep(self.delay_sec)

                if self.mode == "timeout":
                    time.sleep(1.5)
                    continue

                if self.mode == "exception":
                    # Return Modbus Exception 0x02 (Illegal Data Address)
                    err_fc = function_code | 0x80
                    exc_code = 0x02
                    resp_pdu = struct.pack(">BBB", unit_id, err_fc, exc_code)
                    mbap = struct.pack(">HHH", trans_id, 0, len(resp_pdu))
                    conn.sendall(mbap + resp_pdu)
                    continue

                if function_code == FC_WRITE_SINGLE_REGISTER:
                    reg_addr, reg_val = struct.unpack(">HH", pdu_and_unit[2:6])
                    with self._lock:
                        self.registers[reg_addr] = reg_val
                        self.write_history.append((reg_addr, reg_val))

                    # Normal echo response for FC 06
                    resp_pdu = pdu_and_unit
                    mbap = struct.pack(">HHH", trans_id, 0, len(resp_pdu))
                    conn.sendall(mbap + resp_pdu)

                elif function_code == FC_READ_HOLDING_REGISTERS:
                    reg_addr, count = struct.unpack(">HH", pdu_and_unit[2:6])
                    byte_count = count * 2
                    with self._lock:
                        values = [self.registers.get(reg_addr + i, 0) for i in range(count)]
                    fmt = ">BBB" + "H" * count
                    resp_pdu = struct.pack(fmt, unit_id, function_code, byte_count, *values)
                    mbap = struct.pack(">HHH", trans_id, 0, len(resp_pdu))
                    conn.sendall(mbap + resp_pdu)

        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _recv_exact(self, conn: socket.socket, n: int) -> Optional[bytes]:
        data = b""
        while len(data) < n:
            try:
                chunk = conn.recv(n - len(data))
                if not chunk:
                    return None
                data += chunk
            except Exception:
                return None
        return data

    def stop(self) -> None:
        self._running = False
        try:
            self.server_sock.close()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


# ============================================================================
# Synthetic Detection Item Generator
# ============================================================================

def make_mock_tracked_ball(
    track_id: int,
    diameter_mm: float,
    px_per_mm: float = 1.5384615384615385,
    center: Tuple[float, float] = (500.0, 500.0)
) -> Dict[str, Any]:
    """Generates a synthetic ByteTrack ball item matching calibrated pixel geometry."""
    diameter_px = diameter_mm * px_per_mm
    cx, cy = center
    half = diameter_px / 2.0
    return {
        "track_id": track_id,
        "bbox": [cx - half, cy - half, cx + half, cy + half],
        "confidence": 0.88,
        "class_id": 0,
        "status": "matched"
    }


class TestPLCTriggerSuite(unittest.TestCase):
    """Automated test suite verifying binary level-based PLC output behaviors."""

    def setUp(self) -> None:
        self.mock_server = MockModbusTCPServer(mode="normal")

    def tearDown(self) -> None:
        self.mock_server.stop()

    def create_mock_trigger(self, **kwargs) -> PLCTrigger:
        """Helper to create a PLCTrigger with real socket writes explicitly enabled for testing."""
        if "enable_real_writes" not in kwargs:
            kwargs["enable_real_writes"] = True
        return PLCTrigger(**kwargs)

    # ------------------------------------------------------------------------
    # Test 1: PLC connection and manual write operations (1 and 0)
    # ------------------------------------------------------------------------
    def test_01_manual_write_operations_binary_level(self) -> None:
        """Requirement: Verify TCP connect and write binary values 1 (ON) and 0 (OFF) to holding register 0."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            unit_id=1,
            register_address=0,
            timeout=1.0,
            confirm_frames=1,
            rearm_frames=1
        )
        # 1. Write ON (1)
        ok1 = trigger.manual_trigger(1)
        self.assertTrue(ok1, "Manual write 1 (ON) failed")
        self.assertEqual(self.mock_server.registers.get(0), 1, "Holding register 0 should be 1")
        self.assertEqual(trigger.manual_read_register(0), 1)

        # 2. Write OFF (0)
        ok0 = trigger.manual_trigger(0)
        self.assertTrue(ok0, "Manual write 0 (OFF) failed")
        self.assertEqual(self.mock_server.registers.get(0), 0, "Holding register 0 should be 0")
        self.assertEqual(trigger.manual_read_register(0), 0)

        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 2: Detection counts below 5: initial safe sync and no ON write
    # ------------------------------------------------------------------------
    def test_02_counts_below_five_initial_sync_and_no_on_write(self) -> None:
        """Requirement: Initial startup synchronizes 0 (OFF); counts below 5 never write 1 (ON)."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            confirm_frames=3,
            rearm_frames=3,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        # Initial safe state synchronization wrote 0
        self.assertEqual(self.mock_server.registers.get(0), 0)

        # Feed multiple frames with counts below 5
        for cnt in [0, 1, 2, 3, 4, 3, 2, 4, 4, 4]:
            res = trigger.process_frame_count(cnt)
            self.assertFalse(res["triggered"], f"Count {cnt} falsely triggered ON!")
            self.assertEqual(res["output_state"], 0)

        time.sleep(0.1)
        # Ensure NO write with value 1 occurred
        on_writes = [w for w in self.mock_server.write_history if w[1] == 1]
        self.assertEqual(len(on_writes), 0, "Must NEVER write 1 when count < 5")
        self.assertEqual(self.mock_server.registers.get(0), 0)
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 3: Qualifying condition changes false -> true: write 1
    # ------------------------------------------------------------------------
    def test_03_qualifying_condition_false_to_true_writes_one(self) -> None:
        """Requirement: Reaching 5 qualifying balls transitions output from 0 to 1."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            unit_id=1,
            register_address=0,
            target_count=5,
            confirm_frames=3,
            rearm_frames=3,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        # Frame 1 and 2: debouncing (confirm_frames = 3)
        trigger.process_frame_count(5)
        trigger.process_frame_count(5)
        on_writes_pre = [w for w in self.mock_server.write_history if w[1] == 1]
        self.assertEqual(len(on_writes_pre), 0, "Premature ON write before debounce completion")

        # Frame 3: confirmed! Output must transition to 1
        trigger.process_frame_count(5)
        time.sleep(0.15)

        self.assertEqual(self.mock_server.registers.get(0), 1, "Must set register 0 to 1 (ON)")
        on_writes_post = [w for w in self.mock_server.write_history if w[1] == 1]
        self.assertEqual(len(on_writes_post), 1, "Exactly one write with value 1 should occur")
        self.assertEqual(trigger._last_written_state, 1)
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 4: Condition remains true: output stays 1 without duplicate writes
    # ------------------------------------------------------------------------
    def test_04_condition_remains_true_no_unnecessary_duplicate_writes(self) -> None:
        """Requirement: Count remaining at 5 keeps output at 1 without unnecessary duplicate writes."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            confirm_frames=2,
            rearm_frames=2,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        # Transition to ON
        trigger.process_frame_count(5)
        trigger.process_frame_count(5)
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 1)
        writes_after_turn_on = len(self.mock_server.write_history)

        # Keep count at 5 for 25 subsequent video frames
        for _ in range(25):
            res = trigger.process_frame_count(5)
            self.assertTrue(res["triggered"])
            self.assertEqual(res["output_state"], 1)

        time.sleep(0.1)
        # Verify write history count did NOT increase
        self.assertEqual(
            len(self.mock_server.write_history),
            writes_after_turn_on,
            "Duplicate writes sent while condition remained true!"
        )
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 5: Condition changes true -> false: write 0, and becomes true again: write 1
    # ------------------------------------------------------------------------
    def test_05_condition_transitions_write_zero_and_rearms_write_one(self) -> None:
        """Requirement: Output transitions reliably: 1 (ON) -> 0 (OFF) -> 1 (ON)."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            confirm_frames=2,
            rearm_frames=2,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        # 1. Condition True -> Output 1
        trigger.process_frame_count(5)
        trigger.process_frame_count(5)
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 1)

        # 2. Condition False -> Output 0 (debounce rearm_frames = 2)
        trigger.process_frame_count(0)
        trigger.process_frame_count(0)
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 0, "Must write 0 (OFF) when count drops below 5")
        self.assertEqual(trigger._last_written_state, 0)

        # 3. Condition True again -> Output 1 again
        trigger.process_frame_count(5)
        trigger.process_frame_count(5)
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 1, "Must write 1 (ON) when condition is satisfied again")
        self.assertEqual(trigger._last_written_state, 1)

        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 6: PLC unavailable or disconnected: detection continues without crashing
    # ------------------------------------------------------------------------
    def test_06_plc_unavailable_no_crash(self) -> None:
        """Requirement: If PLC is unreachable, process_frame_count returns cleanly without raising or crashing."""
        dead_port = 59999
        trigger = self.create_mock_trigger(
            host="127.0.0.1",
            port=dead_port,
            target_count=5,
            confirm_frames=1,
            rearm_frames=1,
            retry_interval=0.5,
            timeout=0.2
        )
        trigger.start()
        time.sleep(0.05)

        for _ in range(10):
            res = trigger.process_frame_count(5)
            self.assertIsInstance(res, dict)
            self.assertFalse(res["connected"])

        for _ in range(25):
            if trigger._total_triggers_failed > 0:
                break
            time.sleep(0.1)

        self.assertGreater(trigger._total_triggers_failed, 0)
        self.assertIsNone(trigger._last_written_state, "Failed write must not mark state as written")
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 7: Write timeout or Modbus error: error logged and retries controlled
    # ------------------------------------------------------------------------
    def test_07_modbus_exception_controlled_retries(self) -> None:
        """Requirement: Modbus exception does not mark state as written; retries are rate-limited."""
        exc_server = MockModbusTCPServer(mode="exception")
        try:
            trigger = self.create_mock_trigger(
                host=exc_server.host,
                port=exc_server.port,
                target_count=5,
                confirm_frames=1,
                retry_interval=0.5,
                timeout=0.3
            )
            trigger.start()
            time.sleep(0.05)

            # Request state 1
            trigger.process_frame_count(5)
            time.sleep(0.15)

            # Write failed due to exception
            self.assertNotEqual(trigger._last_written_state, 1, "Failed write must not update _last_written_state to 1")
            self.assertGreaterEqual(trigger._total_triggers_failed, 1)

            # Feed more frames within retry_interval (0.5s): retries are rate-limited
            for _ in range(5):
                trigger.process_frame_count(5)
                time.sleep(0.02)

            self.assertLessEqual(trigger._total_triggers_failed, 2, "Retry policy failed to rate-limit writes")
            trigger.stop()
        finally:
            exc_server.stop()

    # ------------------------------------------------------------------------
    # Test 8: Fallback Raw Socket Driver Direct Protocol Fidelity (1 and 0)
    # ------------------------------------------------------------------------
    def test_08_raw_socket_driver_direct_write_and_read(self) -> None:
        """Requirement: Verify standard library socket fallback writes FC 06 (values 1 and 0) and reads FC 03."""
        driver = RawSocketModbusDriver(
            host=self.mock_server.host,
            port=self.mock_server.port,
            unit_id=1,
            timeout=1.0
        )
        self.assertTrue(driver.connect())

        # Write 1
        ok1 = driver.write_register(0, 1)
        self.assertTrue(ok1, "Raw socket driver FC 06 write 1 failed")
        self.assertEqual(self.mock_server.registers.get(0), 1)
        read_back1 = driver.read_holding_registers(0, 1)
        self.assertEqual(read_back1, [1])

        # Write 0
        ok0 = driver.write_register(0, 0)
        self.assertTrue(ok0, "Raw socket driver FC 06 write 0 failed")
        self.assertEqual(self.mock_server.registers.get(0), 0)
        read_back0 = driver.read_holding_registers(0, 1)
        self.assertEqual(read_back0, [0])

        driver.close()

    # ------------------------------------------------------------------------
    # Test 9: 4 balls greater than 40 mm: output stays 0
    # ------------------------------------------------------------------------
    def test_09_four_balls_greater_than_40mm_no_trigger_on(self) -> None:
        """Requirement: 4 balls greater than 40 mm -> output stays 0 (OFF)."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            min_diameter_mm=40.0,
            confirm_frames=2,
            rearm_frames=2,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        balls_40mm_plus = [
            make_mock_tracked_ball(track_id=i, diameter_mm=45.0)
            for i in range(1, 5)
        ]

        for _ in range(6):
            res = trigger.process_tracked_balls(balls_40mm_plus)
            self.assertEqual(res["count"], 4)
            self.assertEqual(res["qualifying_count"], 4)
            self.assertFalse(res["triggered"])
            self.assertEqual(res["output_state"], 0)

        time.sleep(0.1)
        on_writes = [w for w in self.mock_server.write_history if w[1] == 1]
        self.assertEqual(len(on_writes), 0, "No ON writes when count of >40mm balls is 4")
        self.assertEqual(self.mock_server.registers.get(0), 0)
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 10: 5 balls greater than 40 mm: transitions to 1 (ON)
    # ------------------------------------------------------------------------
    def test_10_five_balls_greater_than_40mm_transitions_to_one(self) -> None:
        """Requirement: 5 balls greater than 40 mm -> writes 1 (ON)."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            unit_id=1,
            register_address=0,
            target_count=5,
            min_diameter_mm=40.0,
            confirm_frames=2,
            rearm_frames=2,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        balls_5 = [
            make_mock_tracked_ball(track_id=1, diameter_mm=42.0),
            make_mock_tracked_ball(track_id=2, diameter_mm=44.0),
            make_mock_tracked_ball(track_id=3, diameter_mm=41.5),
            make_mock_tracked_ball(track_id=4, diameter_mm=45.0),
            make_mock_tracked_ball(track_id=5, diameter_mm=46.0),
        ]

        # Debounce frame 1
        res1 = trigger.process_tracked_balls(balls_5)
        self.assertEqual(res1["qualifying_count"], 5)

        # Debounce frame 2: confirmed!
        res2 = trigger.process_tracked_balls(balls_5)
        self.assertEqual(res2["qualifying_count"], 5)

        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 1, "Register 0 must be set to 1")
        self.assertEqual(trigger._last_written_state, 1)
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 11: 6 balls greater than 40 mm: stays 1, zero duplicate writes
    # ------------------------------------------------------------------------
    def test_11_six_balls_greater_than_40mm_stays_one_no_duplicate_writes(self) -> None:
        """Requirement: 6 balls greater than 40 mm -> writes 1, no repeated duplicate writes."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            unit_id=1,
            register_address=0,
            target_count=5,
            min_diameter_mm=40.0,
            confirm_frames=2,
            rearm_frames=2,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        balls_6 = [
            make_mock_tracked_ball(track_id=i, diameter_mm=43.0)
            for i in range(1, 7)
        ]

        trigger.process_tracked_balls(balls_6)
        trigger.process_tracked_balls(balls_6)
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 1)
        history_len = len(self.mock_server.write_history)

        # Stream 20 consecutive frames with all 6 balls present
        for _ in range(20):
            res = trigger.process_tracked_balls(balls_6)
            self.assertEqual(res["qualifying_count"], 6)
            self.assertTrue(res["triggered"])
            self.assertEqual(res["output_state"], 1)

        time.sleep(0.1)
        self.assertEqual(len(self.mock_server.write_history), history_len, "Must NOT repeatedly write 1")
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 12: 5 total detected balls but only 4 greater than 40 mm: stays 0
    # ------------------------------------------------------------------------
    def test_12_five_total_balls_only_four_greater_than_40mm_output_stays_zero(self) -> None:
        """Requirement: 5 total detected balls but only 4 greater than 40 mm -> output stays 0."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            min_diameter_mm=40.0,
            confirm_frames=2,
            rearm_frames=2,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        mixed_balls = [
            make_mock_tracked_ball(track_id=1, diameter_mm=45.0),
            make_mock_tracked_ball(track_id=2, diameter_mm=43.0),
            make_mock_tracked_ball(track_id=3, diameter_mm=42.0),
            make_mock_tracked_ball(track_id=4, diameter_mm=41.0),
            make_mock_tracked_ball(track_id=5, diameter_mm=32.0),  # Under 40 mm!
        ]

        for _ in range(10):
            res = trigger.process_tracked_balls(mixed_balls)
            self.assertEqual(res["count"], 5)
            self.assertEqual(res["qualifying_count"], 4)
            self.assertFalse(res["triggered"])
            self.assertEqual(res["output_state"], 0)

        time.sleep(0.1)
        on_writes = [w for w in self.mock_server.write_history if w[1] == 1]
        self.assertEqual(len(on_writes), 0)
        self.assertEqual(self.mock_server.registers.get(0), 0)
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 13: Balls between greater than 25 mm and 40 mm: detected but do not qualify
    # ------------------------------------------------------------------------
    def test_13_balls_between_25mm_and_40mm_do_not_qualify(self) -> None:
        """Requirement: Balls between 25 mm and 40 mm do not qualify; output remains 0."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            min_diameter_mm=40.0,
            confirm_frames=2,
            rearm_frames=2,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        medium_balls = [
            make_mock_tracked_ball(track_id=1, diameter_mm=26.0),
            make_mock_tracked_ball(track_id=2, diameter_mm=28.5),
            make_mock_tracked_ball(track_id=3, diameter_mm=32.0),
            make_mock_tracked_ball(track_id=4, diameter_mm=35.0),
            make_mock_tracked_ball(track_id=5, diameter_mm=38.0),
            make_mock_tracked_ball(track_id=6, diameter_mm=39.5),
        ]

        for b in medium_balls:
            d_mm = trigger.calculate_diameter_mm(b["bbox"])
            self.assertGreater(d_mm, 25.0)
            self.assertLessEqual(d_mm, 40.0)

        for _ in range(5):
            res = trigger.process_tracked_balls(medium_balls)
            self.assertEqual(res["count"], 6)
            self.assertEqual(res["qualifying_count"], 0)
            self.assertFalse(res["triggered"])
            self.assertEqual(res["output_state"], 0)

        time.sleep(0.1)
        self.assertEqual(self.mock_server.registers.get(0), 0)
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 14: Full batch cycle: ON (1) -> OFF (0) -> ON (1)
    # ------------------------------------------------------------------------
    def test_14_full_batch_cycle_with_qualifying_balls(self) -> None:
        """Requirement: New batch cycle transitions output 1 -> 0 -> 1 cleanly."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            min_diameter_mm=40.0,
            confirm_frames=2,
            rearm_frames=2,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        # Batch 1: 5 balls > 40 mm
        batch1_balls = [make_mock_tracked_ball(track_id=i, diameter_mm=44.0) for i in range(1, 6)]
        trigger.process_tracked_balls(batch1_balls)
        trigger.process_tracked_balls(batch1_balls)
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 1)

        # Batch 1 clears (pan emptied)
        trigger.process_tracked_balls([])
        trigger.process_tracked_balls([])
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 0, "Must write 0 when batch clears")

        # Batch 2: new set of 5 balls > 40 mm
        batch2_balls = [make_mock_tracked_ball(track_id=i, diameter_mm=42.5) for i in range(6, 11)]
        trigger.process_tracked_balls(batch2_balls)
        trigger.process_tracked_balls(batch2_balls)
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 1, "Must write 1 for Batch 2")
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 15: PLC unavailable: camera and detection continue working
    # ------------------------------------------------------------------------
    def test_15_plc_unavailable_detection_continues_smoothly(self) -> None:
        """Requirement: PLC unavailable -> camera and detection continue working without latency spike or crash."""
        dead_port = 59998
        trigger = self.create_mock_trigger(
            host="127.0.0.1",
            port=dead_port,
            target_count=5,
            min_diameter_mm=40.0,
            confirm_frames=1,
            rearm_frames=1,
            retry_interval=0.5,
            timeout=0.2
        )
        trigger.start()
        time.sleep(0.05)

        balls_5 = [make_mock_tracked_ball(track_id=i, diameter_mm=45.0) for i in range(1, 6)]

        for _ in range(5):
            t_start = time.perf_counter()
            res = trigger.process_tracked_balls(balls_5)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            self.assertLess(elapsed_ms, 15.0, f"Frame processing blocked for {elapsed_ms:.2f} ms!")
            self.assertEqual(res["count"], 5)
            self.assertEqual(res["qualifying_count"], 5)
            self.assertFalse(res["connected"])

        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 16: Real writes disabled by default (Safety Guarantee)
    # ------------------------------------------------------------------------
    def test_16_real_writes_disabled_by_default_prevents_network_writes(self) -> None:
        """Requirement: enable_real_writes is False by default; zero physical writes sent to server."""
        trigger = PLCTrigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            confirm_frames=1,
            rearm_frames=1,
            timeout=1.0
        )
        self.assertFalse(trigger.enable_real_writes, "PLCTrigger must default enable_real_writes to False")

        trigger.start()
        time.sleep(0.05)

        balls_5 = [make_mock_tracked_ball(track_id=i, diameter_mm=45.0) for i in range(1, 6)]
        for _ in range(5):
            trigger.process_tracked_balls(balls_5)

        time.sleep(0.15)
        self.assertEqual(len(self.mock_server.write_history), 0, "Real writes must be inhibited when enable_real_writes=False")
        self.assertEqual(self.mock_server.client_connections, 0, "Zero TCP connections opened when real writes disabled")
        self.assertEqual(self.mock_server.registers.get(0), 0)

        # Manual trigger must not claim success when nothing was written (dry-run)
        manual_ok = trigger.manual_trigger(1)
        self.assertFalse(manual_ok, "Dry-run manual write must not be reported as a successful write")
        self.assertEqual(len(self.mock_server.write_history), 0, "Manual trigger must not send network packet")
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 17: PLC Trigger disabled by default returns clean telemetry
    # ------------------------------------------------------------------------
    def test_17_trigger_disabled_clean_telemetry(self) -> None:
        """Requirement: When trigger is disabled (enabled=False), process_frame_count returns cleanly."""
        trigger = PLCTrigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            enabled=False
        )
        self.assertFalse(trigger.enabled)

        res = trigger.process_frame_count(5)
        self.assertEqual(res["status"], "DISABLED")
        self.assertFalse(res["triggered"])
        self.assertEqual(res["output_state"], 0)
        self.assertEqual(res["count"], 5)

        balls_5 = [make_mock_tracked_ball(track_id=i, diameter_mm=45.0) for i in range(1, 6)]
        res_balls = trigger.process_tracked_balls(balls_5)
        self.assertEqual(res_balls["status"], "DISABLED")
        self.assertFalse(res_balls["triggered"])
        self.assertEqual(res_balls["output_state"], 0)
        self.assertEqual(len(self.mock_server.write_history), 0)

    # ------------------------------------------------------------------------
    # Test 18: Strict >40 mm boundary qualification test
    # ------------------------------------------------------------------------
    def test_18_strict_greater_than_40mm_boundary_qualification(self) -> None:
        """Requirement: Ball diameter must be strictly greater than 40 mm (40.0 mm does not qualify, 40.05 mm qualifies)."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            target_count=5,
            min_diameter_mm=40.0,
            confirm_frames=1,
            rearm_frames=1,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.08)

        # 1. Exactly 40.0 mm ball
        exact_40 = make_mock_tracked_ball(track_id=1, diameter_mm=40.000)
        d_exact = trigger.calculate_diameter_mm(exact_40["bbox"])
        self.assertAlmostEqual(d_exact, 40.0, places=2)

        # 2. 40.05 mm ball (strictly greater)
        just_over = make_mock_tracked_ball(track_id=2, diameter_mm=40.05)
        d_over = trigger.calculate_diameter_mm(just_over["bbox"])
        self.assertGreater(d_over, 40.0)

        # 5 balls of exactly 40.0 mm: must NOT qualify
        exact_5 = [make_mock_tracked_ball(track_id=i, diameter_mm=40.0) for i in range(1, 6)]
        res_exact = trigger.process_tracked_balls(exact_5)
        self.assertEqual(res_exact["qualifying_count"], 0, "40.0 mm balls must NOT qualify (strictly >40 mm required)")
        self.assertFalse(res_exact["triggered"])
        self.assertEqual(self.mock_server.registers.get(0), 0)

        # 5 balls of 40.2 mm: MUST qualify and trigger output 1
        over_5 = [make_mock_tracked_ball(track_id=i, diameter_mm=40.2) for i in range(1, 6)]
        res_over = trigger.process_tracked_balls(over_5)
        self.assertEqual(res_over["qualifying_count"], 5)
        time.sleep(0.15)
        self.assertEqual(self.mock_server.registers.get(0), 1, "5 balls > 40 mm must write 1 (ON)")

        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 19: Central configuration loading with UTF-8 BOM handling
    # ------------------------------------------------------------------------
    def test_19_utf8_bom_config_loading_and_precedence(self) -> None:
        """Requirement: Configuration loading handles UTF-8 BOM in JSON files and sets correct production values."""
        cfg = get_system_config()
        self.assertIsInstance(cfg, dict)
        self.assertIn("plc", cfg)

        plc = cfg["plc"]
        self.assertEqual(plc.get("host"), "192.168.10.2")
        self.assertEqual(plc.get("port"), 502)
        self.assertEqual(plc.get("unit_id"), 1)
        self.assertEqual(plc.get("register_address"), 0)
        self.assertEqual(plc.get("trigger_value"), 1)
        self.assertEqual(plc.get("target_count"), 5)
        self.assertEqual(plc.get("min_diameter_mm"), 40.0)

        # Safety: both disabled by default
        self.assertFalse(plc.get("enable_real_writes"), "enable_real_writes must be False by default")
        self.assertFalse(plc.get("enable_plc_trigger"), "enable_plc_trigger must be False by default")

    # ------------------------------------------------------------------------
    # Test 20: Integration runner initialization with PLC disabled by default
    # ------------------------------------------------------------------------
    def test_20_integration_runner_plc_disabled_by_default(self) -> None:
        """Requirement: OptimizedLiveCameraRunner initializes with PLC trigger and writes disabled by default."""
        try:
            from live_camera_app_optimized import OptimizedLiveCameraRunner
        except ImportError:
            from gunny_balls_jetson_deployment.live_camera_app_optimized import OptimizedLiveCameraRunner

        runner = OptimizedLiveCameraRunner(no_display=True)
        self.assertFalse(runner.plc_trigger.enabled, "PLC trigger must be disabled by default")
        self.assertFalse(runner.plc_trigger.enable_real_writes, "Real writes must be disabled by default")
        self.assertFalse(runner.plc_manager.enabled, "PLC manager must be disabled in Modbus TCP mode")
        self.assertEqual(runner.plc_trigger.min_diameter_mm, 40.0)
        self.assertEqual(runner.plc_trigger.target_count, 5)

    # ------------------------------------------------------------------------
    # Test 21: Application starts with unknown PLC state: explicit safe synchronization
    # ------------------------------------------------------------------------
    def test_21_startup_synchronization_safe_initial_state(self) -> None:
        """Requirement: At startup, does not assume PLC is OFF; explicitly synchronizes initial safe state (0)."""
        # Pre-set mock server register to 999 to simulate unknown/dirty PLC register state
        self.mock_server.registers[0] = 999

        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            timeout=1.0
        )
        trigger.start()
        time.sleep(0.12)

        # Worker startup must synchronize desired state 0 to register 0
        self.assertEqual(self.mock_server.registers.get(0), 0, "Initial state 0 must be written to dirty register")
        self.assertEqual(trigger._last_written_state, 0, "Last written state must record 0 upon successful sync")
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 22: Modbus write failure does not mark state as written; retries with backoff
    # ------------------------------------------------------------------------
    def test_22_modbus_write_failure_preserves_state_and_retries(self) -> None:
        """Requirement: Failed writes must not mark state as written; retries appropriately."""
        trigger = self.create_mock_trigger(
            host="127.0.0.1",
            port=59997,  # dead port
            timeout=0.15,
            retry_interval=0.5
        )
        trigger.start()
        for _ in range(15):
            if "INITIAL SYNC FAILED" in trigger._last_status_message:
                break
            time.sleep(0.05)

        self.assertIsNone(trigger._last_written_state, "Unsuccessful startup write must not mark state")
        self.assertIn("INITIAL SYNC FAILED", trigger._last_status_message)
        trigger.stop()

    # ------------------------------------------------------------------------
    # Test 23: Reconnection recovery: forces desired state synchronization
    # ------------------------------------------------------------------------
    def test_23_reconnection_restores_desired_state_synchronization(self) -> None:
        """Requirement: Reconnection invalidates cached state and synchronizes desired state to PLC."""
        trigger = self.create_mock_trigger(
            host=self.mock_server.host,
            port=self.mock_server.port,
            timeout=1.0,
            retry_interval=0.4
        )
        trigger.start()
        time.sleep(0.1)
        self.assertEqual(trigger._last_written_state, 0)

        # Simulate disconnect
        trigger._disconnect()
        self.assertFalse(trigger._is_connected)
        self.assertIsNone(trigger._last_written_state, "Disconnect must invalidate cached written state")

        # Mutate server register while disconnected
        self.mock_server.registers[0] = 777

        # Reconnect
        reconnected = trigger._connect()
        self.assertTrue(reconnected)

        # Feed frame to trigger worker check
        trigger.process_frame_count(0)
        time.sleep(0.15)

        # Register 0 must be re-synchronized to 0
        self.assertEqual(self.mock_server.registers.get(0), 0)
        self.assertEqual(trigger._last_written_state, 0)
        trigger.stop()


def run_tests() -> int:
    suite = unittest.TestLoader().loadTestsFromTestCase(TestPLCTriggerSuite)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
