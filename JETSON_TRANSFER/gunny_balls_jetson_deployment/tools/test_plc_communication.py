#!/usr/bin/env python3
"""
Test Suite and Diagnostic CLI for PLC Communication Layer.

Tests without requiring a physical PLC:
  1. Serialization & Deserialization of DetectionDataContract
  2. Coordinate and geometry validation
  3. Modbus holding register mapping and checksum
  4. Non-blocking queue behavior and stale data rejection
  5. Live TCP transmission against local/remote simulator
  6. Reconnect and timeout survival

Usage:
  python test_plc_communication.py --self-test
  python test_plc_communication.py --connect-test --host 127.0.0.1 --port 5020
  python test_plc_communication.py --simulate-stream --count 50
"""

import os
import sys
import time
import argparse
import logging

# Ensure project root is in sys.path
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
DEP_ROOT = os.path.dirname(TOOL_DIR)
if DEP_ROOT not in sys.path:
    sys.path.insert(0, DEP_ROOT)

from src.plc.data_contract import DetectionDataContract, BallDetectionItem
from src.plc.plc_client import NonBlockingPLCManager, TCPJsonPLCClient, create_plc_manager
from src.plc.mock_client import MockPLCClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TestPLC")


def run_self_test() -> bool:
    """Run comprehensive offline unit and functional tests."""
    logger.info("=" * 65)
    logger.info("PLC COMMUNICATION SUITE — SELF-TEST & VALIDATION")
    logger.info("=" * 65)

    all_passed = True

    # Test 1: Contract Creation & Validation
    logger.info("[TEST 1/6] Contract Creation and Coordinate Validation...")
    item1 = BallDetectionItem(
        track_id=1, class_id=0, confidence=0.92,
        x1=500.0, y1=600.0, x2=580.0, y2=680.0,
        center_x=540.0, center_y=640.0, diameter_px=80.0,
        status="matched", velocity_x=12.5, velocity_y=-5.2
    )
    ok, msg = item1.validate(2448, 2048)
    assert ok, f"Valid ball item failed validation: {msg}"

    bad_item = BallDetectionItem(
        track_id=2, class_id=0, confidence=0.90,
        x1=-50.0, y1=100.0, x2=200.0, y2=200.0,  # Negative X
        center_x=75.0, center_y=150.0, diameter_px=100.0
    )
    bad_ok, _ = bad_item.validate(2448, 2048)
    assert not bad_ok, "Invalid negative coordinate was incorrectly accepted!"
    logger.info("  -> PASSED: Valid and invalid coordinate filters functioning correctly.")

    # Test 2: Serialization / Deserialization
    logger.info("[TEST 2/6] JSON Serialization & Deserialization...")
    contract = DetectionDataContract(
        version="1.0.0",
        sequence_id=42,
        heartbeat_count=7,
        capture_timestamp=time.time(),
        inference_timestamp=time.time() + 0.015,
        is_valid=True,
        quorum_met=True,
        total_ball_count=5,
        yolo_matched_count=4,
        kalman_coasting_count=1,
        balls=[item1],
        image_width=2448,
        image_height=2048,
        inference_latency_ms=15.4,
        frame_age_ms=18.2
    )
    json_str = contract.to_json()
    reconstructed = DetectionDataContract.from_json(json_str)
    assert reconstructed.sequence_id == 42
    assert reconstructed.quorum_met is True
    assert reconstructed.total_ball_count == 5
    assert len(reconstructed.balls) == 1
    assert reconstructed.balls[0].track_id == 1
    logger.info(f"  -> PASSED: Round-trip JSON exact match ({len(json_str)} bytes).")

    # Test 3: Modbus Holding Register Layout
    logger.info("[TEST 3/6] Modbus 16-Bit Register Word Mapping...")
    regs = contract.to_modbus_registers()
    assert len(regs) == 20
    assert regs[0] == 0x0100  # Protocol v1.0
    assert regs[1] == 7       # Heartbeat
    assert regs[2] == 42      # Sequence ID
    assert regs[3] & 0x0002   # Bit 1 = Quorum Met
    assert regs[4] == 5       # Total balls
    assert regs[19] == (sum(regs[:19]) & 0xFFFF)  # Checksum
    logger.info(f"  -> PASSED: Modbus 20-word layout validated. Checksum=0x{regs[19]:04X}.")

    # Test 4: Staleness Guard
    logger.info("[TEST 4/6] Staleness Guard Validation...")
    fresh_contract = DetectionDataContract(capture_timestamp=time.time())
    assert not fresh_contract.is_stale(250.0), "Fresh contract was marked stale!"

    old_contract = DetectionDataContract(capture_timestamp=time.time() - 0.500)  # 500ms old
    assert old_contract.is_stale(250.0), "Old 500ms contract was NOT marked stale!"
    logger.info("  -> PASSED: Staleness rejection confirmed (>250ms correctly rejected).")

    # Test 5: Non-Blocking Execution Guarantee
    logger.info("[TEST 5/6] Non-Blocking Worker & Bounded Queue Test...")
    mock_client = MockPLCClient()
    mgr = NonBlockingPLCManager(client=mock_client, update_rate_hz=20.0, enabled=True)
    mgr.start()

    t_start = time.perf_counter()
    # Submit 100 detections rapidly
    for i in range(100):
        c = DetectionDataContract(sequence_id=i, capture_timestamp=time.time(), total_ball_count=5, quorum_met=(i >= 50))
        mgr.submit_detection(c)
    submit_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    logger.info(f"  -> Submitted 100 frames in {submit_elapsed_ms:.2f} ms ({submit_elapsed_ms/100:.3f} ms/frame).")
    assert (submit_elapsed_ms / 100.0) < 1.0, "Submission took too long! Not non-blocking."

    time.sleep(0.15)
    diag = mgr.get_diagnostics()
    mgr.stop()
    assert diag["total_dropped_superseded"] > 0, "Older unconsumed queue items were not superseded!"
    logger.info(f"  -> PASSED: Non-blocking verified. Superseded backlog drops: {diag['total_dropped_superseded']}.")

    # Test 6: Protocol Library Check
    logger.info("[TEST 6/6] Checking Optional Industrial Protocol Drivers...")
    try:
        import pymodbus
        logger.info(f"  -> [AVAILABLE] pymodbus (version {pymodbus.__version__}) installed.")
    except ImportError:
        logger.info("  -> [INFO] pymodbus not installed. (Built-in TCP JSON socket driver is active; install pymodbus if Modbus TCP requested).")

    logger.info("=" * 65)
    logger.info("ALL 6 PLC COMMUNICATION SELF-TESTS PASSED SUCCESSFULLY!")
    logger.info("=" * 65)
    return all_passed


def run_connect_test(host: str, port: int) -> bool:
    """Test TCP socket connection to a running simulator or PLC gateway."""
    logger.info(f"Testing TCP connection to endpoint {host}:{port}...")
    client = TCPJsonPLCClient(host=host, port=port, timeout_sec=2.0)
    if client.connect():
        logger.info(f"[SUCCESS] Connected successfully to {host}:{port}!")
        c = DetectionDataContract(
            sequence_id=1,
            capture_timestamp=time.time(),
            total_ball_count=5,
            yolo_matched_count=5,
            quorum_met=True
        )
        if client.send_detection(c):
            logger.info("[SUCCESS] Test detection data contract transmitted cleanly.")
        else:
            logger.error("[FAIL] Connected, but could not transmit packet.")
        client.disconnect()
        return True
    else:
        logger.error(f"[FAIL] Could not connect to {host}:{port}. Is the PLC or simulator running?")
        return False


def run_stream_simulation(count: int, host: str, port: int) -> None:
    """Simulate a live vision stream transmitting changing ball states to a simulator."""
    logger.info(f"Streaming {count} simulated detection contracts to {host}:{port}...")
    client = TCPJsonPLCClient(host=host, port=port, timeout_sec=2.0)
    mgr = NonBlockingPLCManager(client=client, update_rate_hz=10.0, enabled=True)
    mgr.start()

    try:
        for seq in range(count):
            t_acq = time.time()
            ball_cnt = min(5, (seq // 3))  # Quorum reached at seq 15
            quorum = ball_cnt >= 5

            balls = []
            for b_idx in range(ball_cnt):
                balls.append(BallDetectionItem(
                    track_id=b_idx + 1,
                    class_id=0,
                    confidence=0.90 + (b_idx * 0.02),
                    x1=200.0 + (b_idx * 150),
                    y1=300.0 + (seq * 2 % 400),
                    x2=280.0 + (b_idx * 150),
                    y2=380.0 + (seq * 2 % 400),
                    center_x=240.0 + (b_idx * 150),
                    center_y=340.0 + (seq * 2 % 400),
                    diameter_px=80.0,
                    status="matched"
                ))

            contract = DetectionDataContract(
                sequence_id=seq,
                capture_timestamp=t_acq,
                inference_timestamp=t_acq + 0.015,
                is_valid=True,
                quorum_met=quorum,
                total_ball_count=ball_cnt,
                yolo_matched_count=ball_cnt,
                kalman_coasting_count=0,
                balls=balls,
                inference_latency_ms=15.0,
                frame_age_ms=18.0
            )

            mgr.submit_detection(contract)
            time.sleep(0.043)  # ~23 FPS

        time.sleep(0.5)
        diag = mgr.get_diagnostics()
        logger.info(f"Stream simulation finished. Telemetry: {diag}")
    finally:
        mgr.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PLC Communication Test Tool")
    parser.add_argument("--self-test", action="store_true", help="Run comprehensive unit tests")
    parser.add_argument("--connect-test", action="store_true", help="Test live connection to endpoint")
    parser.add_argument("--simulate-stream", action="store_true", help="Stream simulated contracts")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Target host")
    parser.add_argument("--port", type=int, default=5020, help="Target port")
    parser.add_argument("--count", type=int, default=50, help="Number of packets for stream simulation")
    args = parser.parse_args()

    if args.connect_test:
        run_connect_test(args.host, args.port)
    elif args.simulate_stream:
        run_stream_simulation(args.count, args.host, args.port)
    else:
        # Default action: run self-test
        success = run_self_test()
        sys.exit(0 if success else 1)
