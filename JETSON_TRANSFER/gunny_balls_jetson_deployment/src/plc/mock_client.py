"""
Mock PLC Client for Safe Offline Testing and Validation.

Allows testing full camera pipeline, quorum detection, and contract serialization
without any physical PLC hardware connected.
"""

import time
import logging
from typing import Dict, Any, Optional
from .plc_interface import PLCClientInterface, PLCConnectionStatus
from .data_contract import DetectionDataContract

logger = logging.getLogger("GannyBall.PLCMock")


class MockPLCClient(PLCClientInterface):
    """
    Simulated PLC connection that validates contracts, logs events,
    and records communication telemetry locally.
    """
    def __init__(self, simulate_latency_sec: float = 0.001, drop_rate: float = 0.0):
        self.simulate_latency_sec = simulate_latency_sec
        self.drop_rate = drop_rate
        self.connected = False
        self.status = PLCConnectionStatus.DISCONNECTED

        # Statistics
        self.packets_sent = 0
        self.packets_failed = 0
        self.heartbeats_sent = 0
        self.last_sent_time = 0.0
        self.last_contract: Optional[DetectionDataContract] = None
        self.last_quorum_state = False

    def connect(self) -> bool:
        self.connected = True
        self.status = PLCConnectionStatus.SIMULATED
        logger.info("[MockPLC] Connected in SIMULATED mode. Zero physical writes.")
        return True

    def disconnect(self) -> None:
        self.connected = False
        self.status = PLCConnectionStatus.DISCONNECTED
        logger.info("[MockPLC] Disconnected cleanly.")

    def is_connected(self) -> bool:
        return self.connected

    def send_detection(self, contract: DetectionDataContract) -> bool:
        if not self.connected:
            self.packets_failed += 1
            return False

        # Validate incoming contract
        valid, msg = contract.validate()
        if not valid:
            logger.warning(f"[MockPLC] Rejected invalid contract: {msg}")
            self.packets_failed += 1
            return False

        # Optional simulated latency
        if self.simulate_latency_sec > 0:
            time.sleep(self.simulate_latency_sec)

        self.packets_sent += 1
        self.last_sent_time = time.time()
        self.last_contract = contract

        # Log state changes (e.g. Quorum Met) without flooding frame-by-frame
        if contract.quorum_met != self.last_quorum_state:
            self.last_quorum_state = contract.quorum_met
            state_str = "QUORUM MET (>= 5 balls confirmed)" if contract.quorum_met else "QUORUM DROPPED (< 5 balls)"
            logger.info(
                f"[MockPLC] Transition: {state_str} | Sequence: {contract.sequence_id} | "
                f"Balls: {contract.total_ball_count} (YOLO: {contract.yolo_matched_count}, Coast: {contract.kalman_coasting_count})"
            )

        return True

    def send_heartbeat(self, count: int) -> bool:
        if not self.connected:
            return False
        self.heartbeats_sent += 1
        return True

    def get_status(self) -> Dict[str, Any]:
        return {
            "mode": "SIMULATED",
            "status": self.status.value,
            "connected": self.connected,
            "packets_sent": self.packets_sent,
            "packets_failed": self.packets_failed,
            "heartbeats_sent": self.heartbeats_sent,
            "last_sent_time": self.last_sent_time,
            "latest_quorum": self.last_quorum_state,
        }
