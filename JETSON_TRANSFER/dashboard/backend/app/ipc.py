"""
Gunny Balls Vision & PLC Dashboard — Backend IPC Ingestion Module.
Phase 16 — Hardened Sequence Ordering, Timestamp Aging & Stale Guard.

Guarantees:
  1. Localhost Only: Binds exclusively to 127.0.0.1 (UDP port, default: 9099).
  2. Bounded & Non-Blocking: Single-slot latest-value cache protected by a reentrant lock.
  3. Wall-Clock Timestamp Guard: Rejects packets older than max_payload_age_sec (default: 2.0s)
     or future-skewed beyond max_future_skew_sec (default: 5.0s).
  4. Monotonic Freshness Timer: Computes real-time staleness via time.monotonic() arrival tracking,
     completely decoupled from wall-clock adjustments.
  5. Sequence Rejection Guard: Rejects out-of-order delayed packets (seq < last_accepted_seq)
     without touching cache, sequence counter, or monotonic arrival time.
  6. Conservative Restart Detection: Accepts sequence resets ONLY when sequence resets to near-zero
     (seq <= 1) after a confirmed sequence progression (last_seq >= 5), or a major drop to seq <= 3.
  7. Production Status Normalization: Maps production 'coasting_kalman' to 'coasting' at integration boundary.
  8. Honest Input Source: Reflects HIKROBOT_GIGE vs SIMULATION_VIDEO_FALLBACK vs NO_INPUT.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from pydantic import ValidationError

from .schemas import TelemetryResponseSchema

logger = logging.getLogger("GunnyBall.IPC")

DEFAULT_IPC_HOST = "127.0.0.1"
DEFAULT_IPC_PORT = 9099
DEFAULT_STALE_TIMEOUT_SEC = 1.5
DEFAULT_OFFLINE_TIMEOUT_SEC = 3.5
DEFAULT_MAX_PAYLOAD_AGE_SEC = 2.0
DEFAULT_MAX_FUTURE_SKEW_SEC = 5.0


class TelemetryState(str, Enum):
    """Honest data availability status of the backend IPC ingestion engine."""
    WAITING_FOR_DATA = "WAITING_FOR_DATA"
    LIVE = "LIVE"
    DATA_STALE = "DATA_STALE"
    VISION_OFFLINE = "VISION_OFFLINE"


class IPCTelemetryConsumer:
    """
    Thread-safe IPC Consumer that ingests telemetry JSON datagrams over a local UDP socket
    and caches the latest verified telemetry frame for REST and WebSocket dispatch.
    """

    def __init__(
        self,
        host: str = DEFAULT_IPC_HOST,
        port: int = DEFAULT_IPC_PORT,
        stale_timeout_sec: float = DEFAULT_STALE_TIMEOUT_SEC,
        offline_timeout_sec: float = DEFAULT_OFFLINE_TIMEOUT_SEC,
        max_payload_age_sec: float = DEFAULT_MAX_PAYLOAD_AGE_SEC,
        max_future_skew_sec: float = DEFAULT_MAX_FUTURE_SKEW_SEC,
        file_path: Optional[str] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.stale_timeout_sec = stale_timeout_sec
        self.offline_timeout_sec = offline_timeout_sec
        self.max_payload_age_sec = max_payload_age_sec
        self.max_future_skew_sec = max_future_skew_sec
        self.file_path = file_path

        self._lock = threading.Lock()
        self._latest_telemetry: Optional[TelemetryResponseSchema] = None
        self._last_received_monotonic: Optional[float] = None
        self._last_received_epoch: Optional[float] = None
        self._last_accepted_sequence_id: Optional[int] = None

        # Diagnostic counters
        self._total_received = 0
        self._valid_received = 0
        self._invalid_json_count = 0
        self._invalid_schema_count = 0
        self._rejected_stale_timestamp_count = 0
        self._rejected_future_timestamp_count = 0
        self._rejected_out_of_order_count = 0
        self._rejected_duplicate_count = 0
        self._publisher_restarts = 0
        self._is_synthetic = False
        self._input_source = "NO_INPUT"
        self._source_name = "UNINITIALIZED"

        # Socket and background listener thread
        self._socket: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    # -------------------------------------------------------------------------
    # Lifecycle Control
    # -------------------------------------------------------------------------

    def start(self) -> bool:
        """Start the background UDP listener thread bound strictly to localhost."""
        if self._running:
            return True

        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # Bound receive buffer (64 KB)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            except OSError:
                pass
            sock.bind((self.host, self.port))
            sock.settimeout(0.5)  # Periodic loop timeout for clean shutdown
            self._socket = sock
        except Exception as exc:
            logger.error(f"Failed to bind IPC socket to {self.host}:{self.port}: {exc}")
            return False

        self._running = True
        self._thread = threading.Thread(
            target=self._listen_loop,
            name="GunnyBall-IPC-Listener",
            daemon=True,
        )
        self._thread.start()
        logger.info(f"IPC Telemetry Consumer listening on udp://{self.host}:{self.port}")
        return True

    def stop(self) -> None:
        """Stop background listener and release socket cleanly."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._socket:
            try:
                self._socket.close()
            except Exception:
                pass
            self._socket = None

        logger.info("IPC Telemetry Consumer stopped.")

    def reset(self) -> None:
        """Reset internal telemetry cache and diagnostic counters (useful for tests)."""
        with self._lock:
            self._latest_telemetry = None
            self._last_received_monotonic = None
            self._last_received_epoch = None
            self._last_accepted_sequence_id = None
            self._total_received = 0
            self._valid_received = 0
            self._invalid_json_count = 0
            self._invalid_schema_count = 0
            self._rejected_stale_timestamp_count = 0
            self._rejected_future_timestamp_count = 0
            self._rejected_out_of_order_count = 0
            self._rejected_duplicate_count = 0
            self._publisher_restarts = 0
            self._is_synthetic = False
            self._input_source = "NO_INPUT"
            self._source_name = "UNINITIALIZED"

    # -------------------------------------------------------------------------
    # Core Message Processing & Validation
    # -------------------------------------------------------------------------

    def process_raw_message(self, raw_data: bytes | str) -> Tuple[bool, str]:
        """
        Validate, sequence-check, and ingest an incoming telemetry message.

        Rejection rules:
          1. Malformed JSON or non-dict.
          2. Schema validation failure.
          3. Payload timestamp older than max_payload_age_sec.
          4. Payload timestamp future-skewed beyond max_future_skew_sec.
          5. Sequence number duplicate (seq == last_accepted_seq).
          6. Sequence number regression (seq < last_accepted_seq) that does not
             satisfy the conservative publisher restart rule.

        Returns:
            Tuple of (is_valid: bool, reason_or_status: str)
        """
        with self._lock:
            self._total_received += 1

        # 1. UTF-8 decode & JSON parse
        if isinstance(raw_data, bytes):
            try:
                raw_text = raw_data.decode("utf-8")
            except UnicodeDecodeError:
                with self._lock:
                    self._invalid_json_count += 1
                logger.warning("Rejected non-UTF8 IPC datagram")
                return False, "INVALID_UTF8"
        else:
            raw_text = raw_data

        try:
            payload_dict = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            with self._lock:
                self._invalid_json_count += 1
            logger.warning(f"Rejected malformed JSON in IPC packet: {exc}")
            return False, f"JSON_DECODE_ERROR: {exc}"

        if not isinstance(payload_dict, dict):
            with self._lock:
                self._invalid_json_count += 1
            return False, "JSON_NOT_AN_OBJECT"

        # 2. Deliberate integration mapping: 'coasting_kalman' -> 'coasting'
        if isinstance(payload_dict.get("balls"), list):
            for b in payload_dict["balls"]:
                if isinstance(b, dict) and b.get("status") == "coasting_kalman":
                    b["status"] = "coasting"

        # 3. Strict Pydantic Schema Validation
        try:
            telemetry_model = TelemetryResponseSchema.model_validate(payload_dict)
        except ValidationError as exc:
            with self._lock:
                self._invalid_schema_count += 1
            logger.warning(f"Rejected schema-invalid IPC payload: {exc.error_count()} errors")
            return False, f"SCHEMA_VALIDATION_ERROR: {exc}"

        now_epoch = time.time()
        now_mono = time.monotonic()

        # 4. Wall-Clock Timestamp Aging & Skew Guards
        # Reject packets that were generated in the past beyond acceptable threshold
        payload_age = now_epoch - telemetry_model.timestamp
        if payload_age > self.max_payload_age_sec:
            with self._lock:
                self._rejected_stale_timestamp_count += 1
            logger.warning(
                f"Rejected packet: timestamp is {payload_age:.2f}s in the past (exceeds max allowed age {self.max_payload_age_sec:.2f}s)"
            )
            return False, f"REJECTED_STALE_TIMESTAMP: age={payload_age:.2f}s"

        future_skew = telemetry_model.timestamp - now_epoch
        if future_skew > self.max_future_skew_sec:
            with self._lock:
                self._rejected_future_timestamp_count += 1
            logger.warning(
                f"Rejected packet: timestamp is {future_skew:.2f}s ahead of local clock (exceeds max skew {self.max_future_skew_sec:.2f}s)"
            )
            return False, f"REJECTED_FUTURE_TIMESTAMP: skew={future_skew:.2f}s"

        # 5. Sequence Number & Conservative Restart Handling
        seq = telemetry_model.sequence_id
        with self._lock:
            if self._last_accepted_sequence_id is not None:
                last_seq = self._last_accepted_sequence_id

                # Duplicate sequence check
                if seq == last_seq:
                    self._rejected_duplicate_count += 1
                    logger.warning(f"Rejected duplicate sequence ID {seq}")
                    return False, f"REJECTED_DUPLICATE_SEQUENCE: seq={seq}"

                if seq < last_seq:
                    # Conservative Publisher Restart Rule:
                    # Sequence reset is accepted ONLY if sequence resets to near-zero (seq <= 1)
                    # after a confirmed sequence progression (last_seq >= 5),
                    # OR a major drop to seq <= 3 with a significant gap (last_seq - seq >= 20).
                    is_valid_restart = (
                        (seq <= 1 and last_seq >= 5)
                        or (seq <= 3 and (last_seq - seq) >= 20)
                    )

                    if is_valid_restart:
                        logger.info(
                            f"Conservative publisher restart verified: sequence reset from {last_seq} down to {seq}"
                        )
                        self._publisher_restarts += 1
                    else:
                        # Out-of-order or delayed packet. REJECT without touching cache or timers!
                        self._rejected_out_of_order_count += 1
                        logger.warning(
                            f"Rejected out-of-order packet: sequence {seq} is older than last accepted sequence {last_seq}"
                        )
                        return False, f"REJECTED_OUT_OF_ORDER: seq={seq} < last={last_seq}"

            # Sequence accepted: update sequence baseline
            self._last_accepted_sequence_id = seq

            # 6. Honest Input Source & Simulation Tracking
            self._input_source = telemetry_model.input_source
            # Camera/data source only: PLC dry-run (plc.simulation_mode) does not make live camera data synthetic
            is_sim = (
                telemetry_model.is_simulation
                or telemetry_model.input_source != "HIKROBOT_GIGE"
                or "SYNTHETIC" in telemetry_model.metrics.device.upper()
                or "MOCK" in telemetry_model.metrics.device.upper()
            )
            # Live vision process still waiting for its camera: no input at all, which is not simulation
            no_camera = (telemetry_model.input_source == "NO_INPUT" and not telemetry_model.is_simulation)
            self._is_synthetic = is_sim and not no_camera
            if no_camera:
                self._source_name = "NO_CAMERA_INPUT"
            else:
                self._source_name = (
                    "LIVE_GIGE_CAMERA" if not is_sim
                    else ("SIMULATION_VIDEO_FALLBACK" if telemetry_model.input_source == "SIMULATION_VIDEO_FALLBACK" else "SYNTHETIC_SIMULATOR")
                )

            # 7. Atomically update single-slot cache and arrival timers
            self._latest_telemetry = telemetry_model
            self._last_received_monotonic = now_mono
            self._last_received_epoch = now_epoch
            self._valid_received += 1

        return True, "ACCEPTED"

    # -------------------------------------------------------------------------
    # Telemetry Retrieval & Staleness Detection
    # -------------------------------------------------------------------------

    def get_telemetry(self) -> Tuple[TelemetryState, Optional[TelemetryResponseSchema]]:
        """
        Retrieve the latest telemetry frame with honest real-time staleness evaluation.
        Uses time.monotonic() arrival delta, completely immune to system wall-clock adjustments.

        Returns:
            (TelemetryState, TelemetryResponseSchema | None)
        """
        with self._lock:
            if self._latest_telemetry is None or self._last_received_monotonic is None:
                return TelemetryState.WAITING_FOR_DATA, None

            elapsed = time.monotonic() - self._last_received_monotonic
            base_model = self._latest_telemetry

        # Evaluate freshness thresholds
        if elapsed >= self.offline_timeout_sec:
            # Publisher has stopped publishing completely
            stale_copy = base_model.model_copy(update={"is_stale": True})
            return TelemetryState.VISION_OFFLINE, stale_copy

        if elapsed >= self.stale_timeout_sec:
            # Publisher has stuttered beyond nominal freshness interval
            stale_copy = base_model.model_copy(update={"is_stale": True})
            return TelemetryState.DATA_STALE, stale_copy

        # Live and fresh within tolerance
        live_copy = base_model.model_copy(update={"is_stale": False})
        return TelemetryState.LIVE, live_copy

    def get_diagnostics(self) -> Dict[str, Any]:
        """Return diagnostic metrics for the IPC consumer state."""
        state, telemetry = self.get_telemetry()
        with self._lock:
            now_mono = time.monotonic()
            age_sec = (
                round(now_mono - self._last_received_monotonic, 3)
                if self._last_received_monotonic is not None
                else None
            )
            return {
                "ipc_state": state.value,
                "listening_address": f"{self.host}:{self.port}",
                "is_running": self._running,
                "is_synthetic": self._is_synthetic,
                "input_source": self._input_source,
                "source_name": self._source_name,
                "total_messages_received": self._total_received,
                "valid_messages_received": self._valid_received,
                "invalid_json_count": self._invalid_json_count,
                "invalid_schema_count": self._invalid_schema_count,
                "rejected_stale_timestamp_count": self._rejected_stale_timestamp_count,
                "rejected_future_timestamp_count": self._rejected_future_timestamp_count,
                "rejected_out_of_order_count": self._rejected_out_of_order_count,
                "rejected_duplicate_count": self._rejected_duplicate_count,
                "publisher_restarts": self._publisher_restarts,
                "last_sequence_id": self._last_accepted_sequence_id,
                "last_accepted_sequence_id": self._last_accepted_sequence_id,
                "last_received_epoch": self._last_received_epoch,
                "current_message_age_sec": age_sec,
                "stale_threshold_sec": self.stale_timeout_sec,
                "offline_threshold_sec": self.offline_timeout_sec,
                "max_payload_age_sec": self.max_payload_age_sec,
                "max_future_skew_sec": self.max_future_skew_sec,
            }

    # -------------------------------------------------------------------------
    # Internal UDP Socket Listener Loop
    # -------------------------------------------------------------------------

    def _listen_loop(self) -> None:
        """Internal worker reading datagrams from local UDP socket."""
        while self._running:
            if not self._socket:
                break
            try:
                data, _ = self._socket.recvfrom(65536)
                if data:
                    self.process_raw_message(data)
            except socket.timeout:
                continue
            except OSError:
                # Socket closed during shutdown
                break
            except Exception as exc:
                if self._running:
                    logger.error(f"Unexpected error in IPC listener loop: {exc}")


# Global Singleton for FastAPI application
_CONSUMER_INSTANCE: Optional[IPCTelemetryConsumer] = None
_CONSUMER_LOCK = threading.Lock()


def get_ipc_consumer() -> IPCTelemetryConsumer:
    """Retrieve or initialize the global IPCTelemetryConsumer singleton."""
    global _CONSUMER_INSTANCE
    with _CONSUMER_LOCK:
        if _CONSUMER_INSTANCE is None:
            port = int(os.environ.get("GUNNY_IPC_PORT", str(DEFAULT_IPC_PORT)))
            stale_timeout = float(os.environ.get("GUNNY_IPC_STALE_TIMEOUT", str(DEFAULT_STALE_TIMEOUT_SEC)))
            offline_timeout = float(os.environ.get("GUNNY_IPC_OFFLINE_TIMEOUT", str(DEFAULT_OFFLINE_TIMEOUT_SEC)))
            max_age = float(os.environ.get("GUNNY_IPC_MAX_PAYLOAD_AGE", str(DEFAULT_MAX_PAYLOAD_AGE_SEC)))
            max_skew = float(os.environ.get("GUNNY_IPC_MAX_FUTURE_SKEW", str(DEFAULT_MAX_FUTURE_SKEW_SEC)))
            _CONSUMER_INSTANCE = IPCTelemetryConsumer(
                host=DEFAULT_IPC_HOST,
                port=port,
                stale_timeout_sec=stale_timeout,
                offline_timeout_sec=offline_timeout,
                max_payload_age_sec=max_age,
                max_future_skew_sec=max_skew,
            )
        return _CONSUMER_INSTANCE


# =============================================================================
# Settings Mutation Control Client
# =============================================================================

DEFAULT_CONTROL_PORT = 9098


class SettingsControlClient:
    """
    Client for transmitting settings mutation commands to the running vision process
    over local loopback UDP control socket (default 127.0.0.1:9098).
    """

    def __init__(
        self,
        host: str = DEFAULT_IPC_HOST,
        port: int = DEFAULT_CONTROL_PORT,
        timeout_sec: float = 1.5,
    ) -> None:
        self.host = host
        self.port = port
        self.default_timeout_sec = timeout_sec

    def send_settings_update(
        self,
        settings: Dict[str, Any],
        timeout_sec: float = 1.5
    ) -> Optional[Dict[str, Any]]:
        """
        Send settings update payload to running vision pipeline and wait for response.
        Returns parsed JSON response dictionary or None on timeout/offline.
        """
        cmd = {
            "action": "update_settings",
            "settings": settings,
            "timestamp": time.time(),
        }
        return self._send_command(cmd, timeout_sec=timeout_sec)

    def get_live_settings(self, timeout_sec: float = 1.0) -> Optional[Dict[str, Any]]:
        """Query running vision process for current live settings."""
        cmd = {
            "action": "get_settings",
            "timestamp": time.time(),
        }
        return self._send_command(cmd, timeout_sec=timeout_sec)

    def request_restart(self, reason: str = "dashboard request", timeout_sec: float = 1.5) -> Optional[Dict[str, Any]]:
        """Ask the running vision process for a controlled restart (it exits; its supervisor restarts it)."""
        cmd = {
            "action": "restart_vision",
            "reason": reason,
            "timestamp": time.time(),
        }
        return self._send_command(cmd, timeout_sec=timeout_sec)

    def _send_command(self, cmd: Dict[str, Any], timeout_sec: float = 1.5) -> Optional[Dict[str, Any]]:
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(timeout_sec)
            sock.bind((self.host, 0))  # ephemeral port on localhost
            payload = json.dumps(cmd).encode("utf-8")
            sock.sendto(payload, (self.host, self.port))
            data, _ = sock.recvfrom(65536)
            if data:
                return json.loads(data.decode("utf-8"))
        except (socket.timeout, ConnectionRefusedError, OSError):
            return None
        except Exception as exc:
            logger.warning(f"Error querying vision control socket: {exc}")
            return None
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
        return None


_CONTROL_CLIENT_INSTANCE: Optional[SettingsControlClient] = None


def get_settings_control_client() -> SettingsControlClient:
    """Retrieve global SettingsControlClient singleton."""
    global _CONTROL_CLIENT_INSTANCE
    if _CONTROL_CLIENT_INSTANCE is None:
        port = int(os.environ.get("GUNNY_CONTROL_PORT", str(DEFAULT_CONTROL_PORT)))
        _CONTROL_CLIENT_INSTANCE = SettingsControlClient(host=DEFAULT_IPC_HOST, port=port)
    return _CONTROL_CLIENT_INSTANCE

