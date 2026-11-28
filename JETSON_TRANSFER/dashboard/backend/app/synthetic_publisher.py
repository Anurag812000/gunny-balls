"""
Gunny Balls Vision & PLC Dashboard — Synthetic Test Telemetry Publisher.

Sends representative telemetry messages over local UDP to test backend IPC ingestion
WITHOUT importing or running the production vision system, camera drivers, or Modbus PLC.

Usage:
  # Run continuous streaming at 10 Hz:
  python -m app.synthetic_publisher

  # Send 30 frames and stop:
  python -m app.synthetic_publisher --count 30

  # Send test burst then simulate publisher crash (to test stale detection):
  python -m app.synthetic_publisher --stale-burst 20
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from typing import Any, Dict, List, Optional

DEFAULT_TARGET_HOST = "127.0.0.1"
DEFAULT_TARGET_PORT = 9099
DEFAULT_STREAM_RATE_HZ = 10.0


def create_synthetic_telemetry_dict(
    sequence_id: int,
    timestamp: Optional[float] = None,
    force_quorum: Optional[bool] = None,
    simulation_label: str = "SYNTHETIC_TEST_GENERATOR",
    input_source: str = "SIMULATION_VIDEO_FALLBACK",
    is_simulation: bool = True,
) -> Dict[str, Any]:
    """
    Generate a representative JSON-serializable telemetry payload matching
    the backend TelemetryResponseSchema contract.
    """
    t_now = time.time() if timestamp is None else timestamp
    pan_cx = 300.0
    pan_cy = 270.0
    px_per_mm = 1.5384615

    # 6 Synthetic balls revolving around pan
    ball_templates = [
        {"id": 201, "diameter": 45.0, "angle": 0.5, "radius": 115.0, "speed": 0.05, "status": "matched"},
        {"id": 202, "diameter": 42.5, "angle": 1.7, "radius": 135.0, "speed": -0.04, "status": "matched"},
        {"id": 203, "diameter": 41.2, "angle": 2.9, "radius": 95.0, "speed": 0.06, "status": "matched"},
        {"id": 204, "diameter": 46.1, "angle": 4.1, "radius": 125.0, "speed": -0.03, "status": "matched"},
        {"id": 205, "diameter": 40.8, "angle": 5.2, "radius": 110.0, "speed": 0.04, "status": "coasting"},
        {"id": 206, "diameter": 32.0, "angle": 1.1, "radius": 85.0, "speed": -0.05, "status": "matched"},  # Undersized
    ]

    balls: List[Dict[str, Any]] = []
    qualifying_count = 0

    for b in ball_templates:
        cur_angle = b["angle"] + (sequence_id * b["speed"])
        cx = pan_cx + math.cos(cur_angle) * b["radius"]
        cy = pan_cy + math.sin(cur_angle) * b["radius"]

        box_size = b["diameter"] * px_per_mm
        half = box_size / 2.0
        x1 = int(round(cx - half))
        y1 = int(round(cy - half))
        x2 = int(round(cx + half))
        y2 = int(round(cy + half))

        vx = round(-math.sin(cur_angle) * b["radius"] * b["speed"], 2)
        vy = round(math.cos(cur_angle) * b["radius"] * b["speed"], 2)

        qualifies = b["diameter"] >= 40.0
        if qualifies:
            qualifying_count += 1

        balls.append({
            "id": b["id"],
            "status": b["status"],
            "confidence": 0.92 if b["status"] == "matched" else 0.81,
            "diameter_mm": b["diameter"],
            "bbox": [x1, y1, x2, y2],
            "velocity": [vx, vy],
            "qualifies": qualifies,
            "x": round(cx, 1),
            "y": round(cy, 1),
        })

    quorum_met = (qualifying_count >= 5) if force_quorum is None else force_quorum
    output_state = 1 if quorum_met else 0

    return {
        "timestamp": t_now,
        "sequence_id": sequence_id,
        "is_stale": False,
        "input_source": input_source,
        "is_simulation": is_simulation,
        "total_balls": len(balls),
        "qualifying_balls": qualifying_count,
        "required_balls": 5,
        "quorum_met": quorum_met,
        "balls": balls,
        "plc": {
            "connected": True,
            "host": "192.168.10.2",
            "port": 502,
            "unit_id": 1,
            "register_address": 0,
            "computed_trigger_condition": quorum_met,
            "last_acknowledged_plc_write": output_state,
            "register_read_back": None,
            "register_read_back_status": "NOT_POLLED_IN_LIVE_LOOP",
            "physical_machine_feedback": "NOT_MONITORED_BY_VISION",
            "duplicate_suppression_active": True,
            "consecutive_met_frames": 3 if quorum_met else 0,
            "consecutive_required_frames": 3,
            "last_trigger_timestamp": "2026-10-13 22:30:00.000",
            "total_triggers_sent": 42 if quorum_met else 41,
            "simulation_mode": True,  # Clearly identifies test simulation
        },
        "metrics": {
            "camera_fps": 23.1,
            "live_fps": 23.1,
            "ai_latency_ms": 18.5,
            "ai_fps": 38.0,
            "frame_age_ms": 4.5,
            "device": f"SYNTHETIC_SIMULATOR ({simulation_label})",
            "model": "SYNTHETIC_BENCHMARK_MODEL (NO_WEIGHTS)",
            "resolution": "1224 x 1024 px",
        },
    }


class SyntheticPublisher:
    """Sends synthetic telemetry messages via UDP to local consumer."""

    def __init__(self, host: str = DEFAULT_TARGET_HOST, port: int = DEFAULT_TARGET_PORT) -> None:
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sequence_id = 1

    def send_message(self, message_dict: Dict[str, Any]) -> int:
        """Serialize dictionary to JSON and transmit via UDP."""
        payload = json.dumps(message_dict).encode("utf-8")
        return self.sock.sendto(payload, (self.host, self.port))

    def send_raw(self, raw_bytes: bytes) -> int:
        """Send raw bytes (for testing malformed data)."""
        return self.sock.sendto(raw_bytes, (self.host, self.port))

    def send_synthetic_frame(
        self,
        force_quorum: Optional[bool] = None,
        timestamp: Optional[float] = None,
        input_source: str = "SIMULATION_VIDEO_FALLBACK",
        is_simulation: bool = True,
    ) -> int:
        """Generate and transmit a standard synthetic telemetry frame."""
        data = create_synthetic_telemetry_dict(
            sequence_id=self.sequence_id,
            timestamp=timestamp,
            force_quorum=force_quorum,
            input_source=input_source,
            is_simulation=is_simulation,
        )
        sent = self.send_message(data)
        self.sequence_id += 1
        return sent

    def close(self) -> None:
        """Close UDP socket."""
        try:
            self.sock.close()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Gunny Balls Synthetic Telemetry Publisher")
    parser.add_argument("--host", default=DEFAULT_TARGET_HOST, help="Target host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_TARGET_PORT, help="Target UDP port (default: 9099)")
    parser.add_argument("--rate", type=float, default=DEFAULT_STREAM_RATE_HZ, help="Transmission rate in Hz (default: 10)")
    parser.add_argument("--count", type=int, default=0, help="Number of frames to transmit (0 = continuous)")
    parser.add_argument("--stale-burst", type=int, default=0, help="Send N frames then stop to test stale timeout")
    parser.add_argument(
        "--input-source",
        choices=["HIKROBOT_GIGE", "SIMULATION_VIDEO_FALLBACK", "NO_INPUT"],
        default="SIMULATION_VIDEO_FALLBACK",
        help="Input source identification (default: SIMULATION_VIDEO_FALLBACK)"
    )
    parser.add_argument("--invalid-json", action="store_true", help="Send malformed JSON packet for validation test")
    parser.add_argument("--invalid-schema", action="store_true", help="Send schema-violating packet")
    parser.add_argument("--restart", action="store_true", help="Simulate publisher restart by resetting sequence counter")

    args = parser.parse_args()

    is_sim = (args.input_source != "HIKROBOT_GIGE")
    publisher = SyntheticPublisher(host=args.host, port=args.port)
    interval = 1.0 / max(args.rate, 0.1)

    print(f"[SyntheticPublisher] Transmitting to udp://{args.host}:{args.port} at {args.rate:.1f} Hz")

    if args.invalid_json:
        print("[SyntheticPublisher] Sending malformed JSON packet...")
        publisher.send_raw(b"{bad_json: missing_quotes, [}")
        publisher.close()
        return 0

    if args.invalid_schema:
        print("[SyntheticPublisher] Sending invalid schema packet (missing required fields)...")
        publisher.send_raw(json.dumps({"random_key": 12345, "invalid": True}).encode("utf-8"))
        publisher.close()
        return 0

    total_to_send = args.stale_burst if args.stale_burst > 0 else args.count
    sent_count = 0

    try:
        while True:
            publisher.send_synthetic_frame()
            sent_count += 1
            if sent_count % 10 == 0:
                print(f"[SyntheticPublisher] Sent frame #{publisher.sequence_id - 1}")

            if total_to_send > 0 and sent_count >= total_to_send:
                if args.stale_burst > 0:
                    print(f"[SyntheticPublisher] Stale burst complete ({sent_count} frames sent). Ceasing transmission to test stale detection...")
                break

            time.sleep(interval)

        if args.restart:
            print("[SyntheticPublisher] Simulating publisher restart: sleeping 1.0s and resetting sequence counter to 1...")
            time.sleep(1.0)
            publisher.sequence_id = 1
            for _ in range(15):
                publisher.send_synthetic_frame()
                time.sleep(interval)
            print("[SyntheticPublisher] Post-restart burst complete.")

    except KeyboardInterrupt:
        print("\n[SyntheticPublisher] Stopped by user.")
    finally:
        publisher.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
