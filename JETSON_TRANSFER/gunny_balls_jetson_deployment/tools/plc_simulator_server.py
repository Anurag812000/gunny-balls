#!/usr/bin/env python3
"""
Industrial PLC Communication Simulator Server.

Runs a standalone TCP server simulating an industrial PLC controller receiver.
Validates detection data contracts from the Jetson, tracks latency, checks quorum,
and allows simulating connection loss or delays for safety testing.

Usage:
  python plc_simulator_server.py --port 5020
  python plc_simulator_server.py --port 5020 --drop-after 50
  python plc_simulator_server.py --port 5020 --inject-delay 0.3
"""

import sys
import time
import json
import socket
import logging
import argparse
import threading
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [PLCSimulator]: %(message)s"
)
logger = logging.getLogger("PLCSimulator")


def run_simulator(
    host: str = "0.0.0.0",
    port: int = 5020,
    drop_after: int = 0,
    inject_delay: float = 0.0
):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        server.bind((host, port))
        server.listen(1)
        logger.info("=" * 65)
        logger.info(f"GUNNY BALL INDUSTRIAL PLC SIMULATOR LISTENING ON {host}:{port}")
        logger.info("=" * 65)
        logger.info("Waiting for Jetson Vision System to connect...")
        if drop_after > 0:
            logger.info(f"Simulation Mode: Will drop connection after {drop_after} packets to test reconnect.")
        if inject_delay > 0:
            logger.info(f"Simulation Mode: Injecting {inject_delay:.2f}s latency to test staleness guard.")

        while True:
            client_sock, client_addr = server.accept()
            logger.info(f"[CONNECT] Jetson Vision System connected from {client_addr}")
            client_sock.settimeout(10.0)

            packet_count = 0
            buffer = ""

            try:
                while True:
                    data = client_sock.recv(4096)
                    if not data:
                        logger.info(f"[DISCONNECT] Jetson closed connection ({client_addr}).")
                        break

                    buffer += data.decode("utf-8", errors="ignore")
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()
                        if not line:
                            continue

                        packet_count += 1
                        now = time.time()

                        try:
                            msg = json.loads(line)
                        except json.JSONDecodeError:
                            logger.warning(f"[RECV ERROR] Malformed JSON payload received: {line[:60]}...")
                            continue

                        # Check if heartbeat
                        if msg.get("type") == "heartbeat":
                            hb_count = msg.get("count", 0)
                            logger.debug(f"[HEARTBEAT] Ping #{hb_count} from Jetson.")
                            continue

                        # Parse DetectionDataContract
                        seq = msg.get("sequence_id", 0)
                        ver = msg.get("version", "unknown")
                        quorum = msg.get("quorum_met", False)
                        total_balls = msg.get("total_ball_count", 0)
                        yolo_cnt = msg.get("yolo_matched_count", 0)
                        coast_cnt = msg.get("kalman_coasting_count", 0)
                        t_acq = msg.get("capture_timestamp", 0.0)
                        t_pub = msg.get("publication_timestamp", 0.0)
                        lat_ms = msg.get("inference_latency_ms", 0.0)

                        ref_t = t_acq if t_acq > 0 else t_pub
                        age_ms = (now - ref_t) * 1000.0 if ref_t > 0 else 0.0

                        balls = msg.get("balls", [])
                        ball_summary = ", ".join([f"ID{b.get('track_id')}:({b.get('center_x',0):.0f},{b.get('center_y',0):.0f})" for b in balls[:4]])
                        if len(balls) > 4:
                            ball_summary += f", +{len(balls)-4} more"

                        quorum_badge = ">>> [QUORUM CONFIRMED - READY FOR AUTOMATION] <<<" if quorum else "[WAITING FOR 5 BALLS]"

                        logger.info(
                            f"[PKT #{packet_count:04d}] Seq: {seq:4d} | Age: {age_ms:5.1f}ms | Latency: {lat_ms:4.1f}ms | "
                            f"Total: {total_balls} (YOLO: {yolo_cnt}, Coast: {coast_cnt}) | {quorum_badge}"
                        )
                        if ball_summary:
                            logger.info(f"          Balls: [{ball_summary}]")

                        if inject_delay > 0:
                            time.sleep(inject_delay)

                        if drop_after > 0 and packet_count >= drop_after:
                            logger.warning(f"[SIMULATED OUTAGE] Intentionally dropping connection after {packet_count} packets to test reconnect!")
                            client_sock.close()
                            break

            except socket.timeout:
                logger.warning(f"[TIMEOUT] No data from {client_addr} for 10s. Closing.")
            except Exception as e:
                logger.warning(f"[SOCKET ERROR] {e}")
            finally:
                client_sock.close()
                logger.info("Ready for next connection...\n")

    except KeyboardInterrupt:
        logger.info("\nSimulator shutting down by user request.")
    finally:
        server.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gunny Ball PLC Simulator Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5020, help="Port to listen on (default: 5020)")
    parser.add_argument("--drop-after", type=int, default=0, help="Drop connection after N packets to test reconnect")
    parser.add_argument("--inject-delay", type=float, default=0.0, help="Inject artificial latency (seconds)")
    args = parser.parse_args()

    run_simulator(
        host=args.host,
        port=args.port,
        drop_after=args.drop_after,
        inject_delay=args.inject_delay
    )
