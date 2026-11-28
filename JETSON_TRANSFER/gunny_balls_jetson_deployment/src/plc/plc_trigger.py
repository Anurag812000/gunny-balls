#!/usr/bin/env python3
"""
Siemens S7-1200 Modbus TCP Trigger Module (plc_trigger.py)
===========================================================
Target Platform: NVIDIA Jetson Orin Nano (Ubuntu 22.04 aarch64, Python 3.10)
Target PLC:      Siemens S7-1200 CPU 1214C (Default: 192.168.10.2:502)

Key Operational & Industrial Safety Guarantees:
  1. Level-Based Binary Output Specification:
     Writes integer value 1 (ON) to Modbus TCP holding register address 0 (Unit ID 1)
     when 5 or more qualifying balls (>40 mm) are detected, and integer value 0 (OFF)
     when the condition is not satisfied.
  2. State-Tracking & Duplicate Suppression:
     Tracks last successfully written state to prevent redundant network writes.
     Output stays at 1 while condition remains satisfied, reliably writes 0 when condition
     clears (count < 5), and writes 1 again when satisfied.
  3. Safe Startup & Synchronization:
     Does not assume PLC is OFF at startup. Synchronizes desired state upon connection
     and re-synchronizes after reconnections.
  4. Non-Blocking Decoupled Execution:
     Network communication, socket connect/reconnect, and Modbus write transactions
     occur asynchronously on a background worker thread. Camera acquisition (~23.1 FPS)
     and YOLO inference (~35-45 FPS) are NEVER stalled or blocked by network latency.
  5. Connection Lifecycle & Reconnect Guard:
     Reuses persistent Modbus TCP client connection. Automatically reconnects on
     socket dropouts with controlled backoff intervals (prevents network flooding).
  6. Dual Driver Architecture:
     Primary: PyModbus API (`from pymodbus.client import ModbusTcpClient`).
     Fallback: Standard library socket Modbus TCP client for environments
     where pymodbus is unavailable or encounters version mismatches.
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import socket
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("GunnyBall.PLCTrigger")

# Default Production Configuration
DEFAULT_PLC_HOST: str = "192.168.10.2"
DEFAULT_PLC_PORT: int = 502
DEFAULT_UNIT_ID: int = 1
DEFAULT_REGISTER_ADDRESS: int = 0
DEFAULT_TRIGGER_VALUE: int = 1
DEFAULT_TIMEOUT: float = 3.0

PLC_OUTPUT_ON: int = 1
PLC_OUTPUT_OFF: int = 0
DEFAULT_TARGET_COUNT: int = 5
DEFAULT_CONFIRM_FRAMES: int = 3
DEFAULT_REARM_FRAMES: int = 3
DEFAULT_RETRY_INTERVAL: float = 3.0
DEFAULT_MIN_DIAMETER_MM: float = 40.0
DEFAULT_PX_PER_MM: float = 1.5384615384615385

# Function Codes
FC_WRITE_SINGLE_REGISTER: int = 0x06
FC_READ_HOLDING_REGISTERS: int = 0x03


def _safe_pymodbus_write_register(client: Any, address: int, value: int, unit_id: int) -> Any:
    """
    Call pymodbus write_register with broad version compatibility.
    Handles device_id (pymodbus >= 3.8), slave (pymodbus 3.0-3.7), and unit (pymodbus 2.x).
    """
    try:
        return client.write_register(address=address, value=value, device_id=unit_id)
    except TypeError:
        try:
            return client.write_register(address=address, value=value, slave=unit_id)
        except TypeError:
            return client.write_register(address=address, value=value, unit=unit_id)


def _safe_pymodbus_read_holding(client: Any, address: int, count: int, unit_id: int) -> Any:
    """Call pymodbus read_holding_registers with broad version compatibility."""
    try:
        return client.read_holding_registers(address=address, count=count, device_id=unit_id)
    except TypeError:
        try:
            return client.read_holding_registers(address=address, count=count, slave=unit_id)
        except TypeError:
            return client.read_holding_registers(address=address, count=count, unit=unit_id)


class RawSocketModbusDriver:
    """
    Zero-dependency Modbus TCP client using pure standard-library sockets.
    Provides robust fallback if pymodbus is not installed in the active environment.
    """
    def __init__(self, host: str, port: int, unit_id: int = 1, timeout: float = 3.0) -> None:
        self.host = host
        self.port = port
        self.unit_id = unit_id
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self._tx_id: int = 0

    def connect(self) -> bool:
        self.close()
        sock: Optional[socket.socket] = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            sock.connect((self.host, self.port))
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except (OSError, AttributeError):
                pass
            self.sock = sock
            return True
        except Exception:
            if sock is not None:
                try:
                    sock.close()   # do not leak the socket of a failed connection attempt
                except OSError:
                    pass
            self.close()
            return False

    def close(self) -> None:
        if self.sock:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except (socket.error, OSError):
                pass
            try:
                self.sock.close()
            except (socket.error, OSError):
                pass
            self.sock = None

    @property
    def is_connected(self) -> bool:
        return self.sock is not None

    def write_register(self, address: int, value: int) -> bool:
        if not self.is_connected or self.sock is None:
            if not self.connect():
                return False

        self._tx_id = (self._tx_id % 0xFFFF) + 1
        # MBAP (7 bytes) + PDU (FC 06 + Address 2B + Value 2B = 5 bytes) -> Length = 6
        packet = struct.pack(">HHHBBHH", self._tx_id, 0, 6, self.unit_id, FC_WRITE_SINGLE_REGISTER, address, value)
        try:
            self.sock.sendall(packet)
            resp = self._recv_exact(12)
            resp_tx, resp_proto, resp_len, resp_unit, resp_fc, resp_addr, resp_val = struct.unpack(">HHHBBHH", resp)
            if resp_fc == (FC_WRITE_SINGLE_REGISTER | 0x80):
                return False
            return resp_fc == FC_WRITE_SINGLE_REGISTER and resp_addr == address and resp_val == value
        except Exception:
            self.close()
            return False

    def read_holding_registers(self, address: int, count: int = 1) -> Optional[list[int]]:
        if not self.is_connected or self.sock is None:
            if not self.connect():
                return None

        self._tx_id = (self._tx_id % 0xFFFF) + 1
        packet = struct.pack(">HHHBBHH", self._tx_id, 0, 6, self.unit_id, FC_READ_HOLDING_REGISTERS, address, count)
        try:
            self.sock.sendall(packet)
            hdr = self._recv_exact(9)  # MBAP (7) + FC (1) + ByteCount (1)
            tx_id, proto, length, unit, fc, byte_cnt = struct.unpack(">HHHBBB", hdr)
            if fc == (FC_READ_HOLDING_REGISTERS | 0x80):
                return None
            data_bytes = self._recv_exact(byte_cnt)
            return list(struct.unpack(f">{count}H", data_bytes))
        except Exception:
            self.close()
            return None

    def _recv_exact(self, num_bytes: int) -> bytes:
        if self.sock is None:
            raise ConnectionError("Socket not open")
        chunks = []
        recvd = 0
        while recvd < num_bytes:
            chunk = self.sock.recv(num_bytes - recvd)
            if not chunk:
                raise ConnectionError("Socket closed prematurely")
            chunks.append(chunk)
            recvd += len(chunk)
        return b"".join(chunks)


class PLCTrigger:
    """
    Non-blocking, thread-safe Modbus TCP trigger manager for Siemens S7-1200 PLC.
    Manages connection lifecycle, one-shot latching, debounced condition checking,
    and automatic rearming per batch.
    """

    def __init__(
        self,
        host: str = DEFAULT_PLC_HOST,
        port: int = DEFAULT_PLC_PORT,
        unit_id: int = DEFAULT_UNIT_ID,
        register_address: int = DEFAULT_REGISTER_ADDRESS,
        trigger_value: int = DEFAULT_TRIGGER_VALUE,
        timeout: float = DEFAULT_TIMEOUT,
        target_count: int = DEFAULT_TARGET_COUNT,
        confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
        rearm_frames: int = DEFAULT_REARM_FRAMES,
        retry_interval: float = DEFAULT_RETRY_INTERVAL,
        min_diameter_mm: float = DEFAULT_MIN_DIAMETER_MM,
        calibrator: Optional[Any] = None,
        px_per_mm: Optional[float] = None,
        calibration_file: Optional[str] = None,
        enabled: bool = True,
        simulation_mode: bool = False,
        enable_real_writes: bool = False,
        refresh_interval: float = 0.0,
        readback_verify: bool = False,
        safe_state_on_stop: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.unit_id = unit_id
        self.register_address = register_address
        self.trigger_value = trigger_value
        self.timeout = timeout
        self.target_count = target_count
        self.confirm_frames = confirm_frames
        self.rearm_frames = rearm_frames
        self.retry_interval = retry_interval
        self.min_diameter_mm = float(min_diameter_mm)
        self.enabled = enabled
        self.simulation_mode = simulation_mode
        self.enable_real_writes = bool(enable_real_writes)
        # Periodic re-write of the current desired value while connected (0 = only write on change)
        self.refresh_interval = max(0.0, float(refresh_interval or 0.0))
        # Read holding register back (FC03) after each successful write to confirm the stored value
        self.readback_verify = bool(readback_verify)
        # On stop(), write the documented safe/OFF value 0 if a non-zero value may still be latched
        self.safe_state_on_stop = bool(safe_state_on_stop)
        if int(trigger_value) != PLC_OUTPUT_ON:
            logger.warning(
                f"[PLC] trigger_value={trigger_value} is not used: the output is a binary level "
                f"({PLC_OUTPUT_ON} = condition met, {PLC_OUTPUT_OFF} = not met)."
            )

        # Calibration setup for physical millimeter estimation
        self.calibrator = calibrator
        self._px_per_mm = float(px_per_mm) if px_per_mm is not None else DEFAULT_PX_PER_MM

        target_calib_file = calibration_file
        if not target_calib_file:
            pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            candidate = os.path.join(pkg_root, "calibration", "calibration.json")
            if os.path.exists(candidate):
                target_calib_file = candidate

        if self.calibrator is None and target_calib_file and os.path.exists(target_calib_file):
            try:
                from src.calibration.camera_calibration import CameraCalibrator
                self.calibrator = CameraCalibrator.load(target_calib_file)
                if hasattr(self.calibrator, "px_per_mm") and self.calibrator.px_per_mm:
                    self._px_per_mm = float(self.calibrator.px_per_mm)
            except Exception:
                try:
                    import json
                    with open(target_calib_file, "r", encoding="utf-8-sig") as f:
                        cdata = json.load(f)
                    if "px_per_mm" in cdata and cdata["px_per_mm"]:
                        self._px_per_mm = float(cdata["px_per_mm"])
                except Exception:
                    pass

        # Thread Synchronization & Binary Level Output State Machine
        self._lock = threading.Lock()
        self._is_connected: bool = False
        self._condition_satisfied: bool = False
        self._current_desired_state: int = 0
        self._last_written_state: Optional[int] = None
        self._consecutive_met_frames: int = 0
        self._consecutive_reset_frames: int = 0
        self._batch_id: int = 1
        self._total_triggers_sent: int = 0
        self._total_triggers_failed: int = 0
        self._last_failure_time: float = 0.0
        self._last_reconnect_time: float = 0.0

        # Inspection validity: the condition can only be TRUE/FALSE when current, live inspection data exists
        self._inspection_valid: bool = False
        self._invalid_reason: Optional[str] = "NO_INSPECTION_YET"
        self._last_total_count: Optional[int] = None
        self._last_qualifying_count: Optional[int] = None

        # Write / confirmation tracking (desired value vs. value the PLC acknowledged)
        self._last_write_ok: Optional[bool] = None
        self._last_write_error: Optional[str] = None
        self._last_write_attempt_timestamp: float = 0.0
        self._last_refresh_time: float = 0.0
        self._total_refresh_writes: int = 0
        self._readback_value: Optional[int] = None
        self._readback_status: str = "ACTIVE_AFTER_EACH_WRITE" if self.readback_verify else "NOT_POLLED_IN_LIVE_LOOP"
        self._readback_timestamp: float = 0.0

        # Status tracking for HUD / telemetry
        self._last_status_message: str = self._initial_status_message()
        self._last_write_timestamp: float = 0.0

        # Background Execution Thread
        self._trigger_queue: queue.Queue = queue.Queue(maxsize=5)
        self._running: bool = False
        self._worker_thread: Optional[threading.Thread] = None

        # Underlying Modbus Client
        self._pymodbus_client: Optional[Any] = None
        self._socket_client: Optional[RawSocketModbusDriver] = None
        self._using_pymodbus: bool = False

        self._init_driver()

    @property
    def _triggered(self) -> bool:
        return self._condition_satisfied

    @_triggered.setter
    def _triggered(self, val: bool) -> None:
        self._condition_satisfied = bool(val)

    @property
    def write_mode(self) -> str:
        """DISABLED (trigger off), SIMULATION (no network), LIVE (real Modbus writes) or DRY_RUN (writes not enabled)."""
        if not self.enabled:
            return "DISABLED"
        if self.simulation_mode:
            return "SIMULATION"
        if self.enable_real_writes:
            return "LIVE"
        return "DRY_RUN"

    def _initial_status_message(self) -> str:
        mode = self.write_mode
        if mode == "DISABLED":
            return "DISABLED"
        if mode == "DRY_RUN":
            return "DRY-RUN (WRITES DISABLED)"
        return "INITIALIZING"

    @property
    def condition_state(self) -> str:
        """Authoritative inspection condition: TRUE, FALSE or INVALID (no current valid inspection data)."""
        if not self._inspection_valid:
            return "INVALID"
        return "TRUE" if self._condition_satisfied else "FALSE"

    def _init_driver(self) -> None:
        """Initialize appropriate Modbus driver (PyModbus preferred, socket fallback)."""
        if self.simulation_mode or not self.enabled:
            return

        try:
            from pymodbus.client import ModbusTcpClient  # type: ignore[import-not-found]
            self._pymodbus_client = ModbusTcpClient(
                host=self.host,
                port=self.port,
                timeout=self.timeout
            )
            self._using_pymodbus = True
            logger.debug("[PLC] Using PyModbus ModbusTcpClient driver")
        except ImportError:
            logger.warning("[PLC] pymodbus not installed; using standard library socket driver")
            self._socket_client = RawSocketModbusDriver(
                host=self.host,
                port=self.port,
                unit_id=self.unit_id,
                timeout=self.timeout
            )
            self._using_pymodbus = False

    def start(self) -> None:
        """Start asynchronous background worker thread."""
        if not self.enabled:
            logger.info("[PLC] Trigger manager is DISABLED in configuration.")
            return

        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name="PLCTriggerWorker"
            )
            self._worker_thread.start()
        logger.info("[PLC] Background trigger worker thread started.")

    def stop(self) -> None:
        """
        Clean shutdown of background worker thread and socket.
        With safe_state_on_stop (LIVE mode only), the documented OFF value 0 is written once after the
        worker has exited, because nothing keeps the output synchronized with the condition any more.
        """
        with self._lock:
            was_running = self._running
            self._running = False

        # Unblock worker thread
        try:
            self._trigger_queue.put_nowait({"cmd": "STOP"})
        except queue.Full:
            pass

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        worker_alive = bool(self._worker_thread and self._worker_thread.is_alive())

        if self.safe_state_on_stop and was_running and self.write_mode == "LIVE":
            with self._lock:
                last_written = self._last_written_state
                self._condition_satisfied = False
                self._current_desired_state = PLC_OUTPUT_OFF
                self._inspection_valid = False
                self._invalid_reason = "VISION_STOPPED"
            if worker_alive:
                logger.warning("[PLC] Write worker still busy; skipping final safe-state write to avoid concurrent socket use.")
            elif last_written != PLC_OUTPUT_OFF:
                success, reason = self._execute_write_register(PLC_OUTPUT_OFF)
                self._record_write_result(PLC_OUTPUT_OFF, success, reason, kind="change")
                if success:
                    logger.info("[PLC] Final safe state 0 written on shutdown.")
                else:
                    logger.error(f"[PLC] Final safe state 0 could NOT be written on shutdown: {reason}")

        self._disconnect()
        logger.info("[PLC] Trigger manager stopped cleanly.")

    def _connect(self) -> bool:
        """Attempt TCP connection to PLC with logging."""
        if self.simulation_mode:
            self._is_connected = True
            print(f"[PLC] Connected to {self.host}:{self.port} (SIMULATION)")
            return True

        if not self.enable_real_writes:
            self._is_connected = False
            self._last_status_message = "DISABLED" if not self.enabled else "DRY-RUN (WRITES DISABLED)"
            return False

        if self._using_pymodbus and self._pymodbus_client:
            try:
                connected = self._pymodbus_client.connect()
                if connected:
                    self._is_connected = True
                    print(f"[PLC] Connected to {self.host}:{self.port}")
                    logger.info(f"[PLC] Connected to {self.host}:{self.port}")
                    return True
                else:
                    self._is_connected = False
                    return False
            except Exception as e:
                self._is_connected = False
                logger.debug(f"[PLC] Connection attempt failed: {e}")
                return False
        elif self._socket_client:
            try:
                connected = self._socket_client.connect()
                if connected:
                    self._is_connected = True
                    print(f"[PLC] Connected to {self.host}:{self.port}")
                    logger.info(f"[PLC] Connected to {self.host}:{self.port}")
                    return True
                else:
                    self._is_connected = False
                    return False
            except Exception as e:
                self._is_connected = False
                logger.debug(f"[PLC] Connection attempt failed: {e}")
                return False

        return False

    def _disconnect(self) -> None:
        """Close client connection and invalidate last written state."""
        self._is_connected = False
        self._last_written_state = None
        if self._pymodbus_client:
            try:
                self._pymodbus_client.close()
            except Exception:
                pass
        if self._socket_client:
            try:
                self._socket_client.close()
            except Exception:
                pass

    def _execute_write_register(self, value: int = 1) -> Tuple[bool, str]:
        """
        Execute holding register write operation with specified binary state value (1 or 0).
        Returns: (success: bool, message: str)
        """
        if self.simulation_mode or not self.enable_real_writes:
            time.sleep(0.01)  # Simulate network propagation
            return True, f"Simulation / dry-run write ok (value={value})"

        # Check or re-establish connection
        if not self._is_connected:
            if not self._connect():
                return False, f"Could not connect to PLC at {self.host}:{self.port}"

        try:
            if self._using_pymodbus and self._pymodbus_client:
                result = _safe_pymodbus_write_register(
                    self._pymodbus_client,
                    address=self.register_address,
                    value=value,
                    unit_id=self.unit_id
                )
                if result is None:
                    self._disconnect()
                    return False, "Received null response from PLC"
                if hasattr(result, "isError") and result.isError():
                    self._disconnect()
                    return False, f"Modbus exception: {result}"
                # FC06 response echoes address and value; verify them when the pymodbus version exposes them
                echo_addr = getattr(result, "address", None)
                echo_val = getattr(result, "value", None)
                if echo_val is None:
                    regs = getattr(result, "registers", None)
                    if isinstance(regs, (list, tuple)) and regs:
                        echo_val = regs[0]
                if (echo_addr is not None and int(echo_addr) != int(self.register_address)) or \
                        (echo_val is not None and int(echo_val) != int(value)):
                    self._disconnect()
                    return False, f"FC06 echo mismatch (address={echo_addr}, value={echo_val}, expected {self.register_address}/{value})"
                return True, "Success"

            elif self._socket_client:
                ok = self._socket_client.write_register(
                    address=self.register_address,
                    value=value
                )
                if not ok:
                    self._disconnect()
                    return False, "Raw socket write failed or exception response returned"
                return True, "Success"

            return False, "No Modbus driver available"

        except Exception as exc:
            self._disconnect()
            return False, str(exc)

    def _enqueue_state(self, state: int) -> None:
        """Enqueue state transition command to worker thread."""
        try:
            self._trigger_queue.put_nowait({"cmd": "SET_STATE", "value": state})
        except queue.Full:
            try:
                self._trigger_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._trigger_queue.put_nowait({"cmd": "SET_STATE", "value": state})
            except queue.Full:
                pass

    def _record_write_result(self, value: int, success: bool, reason: str, kind: str = "change") -> None:
        """
        Record the outcome of one write attempt. A failed attempt clears the confirmed value:
        after a failure the PLC register can no longer be assumed to hold any particular value.
        kind: "sync" (startup/reconnect), "change" (desired value changed or retried), "refresh" (periodic re-assert).
        """
        now = time.time()
        with self._lock:
            self._last_write_attempt_timestamp = now
            self._last_write_ok = bool(success)
            if success:
                self._last_written_state = value
                self._last_write_timestamp = now
                self._last_refresh_time = now
                self._last_write_error = None
                if kind == "refresh":
                    self._total_refresh_writes += 1
                else:
                    self._total_triggers_sent += 1
                self._last_status_message = f"SYNCED ({value})" if kind == "sync" else f"OUTPUT ({value})"
            else:
                self._last_written_state = None
                self._total_triggers_failed += 1
                self._last_failure_time = now
                self._last_write_error = reason
                self._last_status_message = f"WRITE FAILED: {reason}"
        if success:
            if kind != "refresh":
                print(f"[PLC] Output value {value} written successfully")
                logger.info(f"[PLC] Output value {value} written successfully ({kind})")
        else:
            print(f"[PLC] Write failed: {reason}")
            logger.error(f"[PLC] Write of value {value} failed ({kind}): {reason}")

    def _read_register_once(self) -> Tuple[Optional[int], Optional[str]]:
        """Read the configured holding register (FC03). Returns (value, error). Worker thread only."""
        try:
            if self._using_pymodbus and self._pymodbus_client:
                res = _safe_pymodbus_read_holding(
                    self._pymodbus_client, address=self.register_address, count=1, unit_id=self.unit_id
                )
                if res is None:
                    return None, "Null read response"
                if hasattr(res, "isError") and res.isError():
                    return None, f"Modbus read exception: {res}"
                regs = getattr(res, "registers", None)
                if not regs:
                    return None, "Read response contained no registers"
                return int(regs[0]), None
            if self._socket_client:
                regs = self._socket_client.read_holding_registers(address=self.register_address, count=1)
                if not regs:
                    return None, "Raw socket read failed or exception response returned"
                return int(regs[0]), None
            return None, "No Modbus driver available"
        except Exception as exc:
            self._disconnect()
            return None, f"Read error: {exc}"

    def _verify_readback(self, expected: int) -> None:
        """After a successful write, read the register back and record whether it holds the expected value."""
        if not self.readback_verify or self.simulation_mode or not self.enable_real_writes:
            return
        value, error = self._read_register_once()
        with self._lock:
            self._readback_timestamp = time.time()
            self._readback_value = value
            if error is not None:
                self._readback_status = "READ_FAILED"
            elif value == expected:
                self._readback_status = "VERIFIED"
            else:
                self._readback_status = "MISMATCH"
        if error is not None:
            logger.warning(f"[PLC] Read-back of register {self.register_address} failed: {error}")
        elif value != expected:
            logger.warning(f"[PLC] Read-back mismatch on register {self.register_address}: read {value}, wrote {expected}")

    def _initial_sync(self) -> None:
        """Initial connection and safe state synchronization on worker startup."""
        if self._connect():
            with self._lock:
                target_state = self._current_desired_state
            success, reason = self._execute_write_register(target_state)
            self._record_write_result(target_state, success, reason, kind="sync")
            if success:
                print(f"[PLC] Initial state {target_state} synchronized successfully")
                logger.info(f"[PLC] Initial state {target_state} synchronized successfully")
                self._verify_readback(target_state)
            else:
                with self._lock:
                    self._last_status_message = f"INITIAL SYNC FAILED: {reason}"
                print(f"[PLC] Initial safe state synchronization failed: {reason}")
                logger.error(f"[PLC] Initial safe state synchronization failed: {reason}")
        else:
            with self._lock:
                self._last_status_message = f"INITIAL SYNC FAILED: Could not connect to PLC at {self.host}:{self.port}"
                self._last_write_ok = False
                self._last_write_error = f"Could not connect to PLC at {self.host}:{self.port}"
                self._last_failure_time = time.time()
            print(f"[PLC] Initial safe state synchronization failed: Could not connect to PLC at {self.host}:{self.port}")
            logger.error(f"[PLC] Initial safe state synchronization failed: Could not connect to PLC at {self.host}:{self.port}")

    def _worker_iteration(self) -> bool:
        """One pass of the write worker. Returns True when a STOP command was received."""
        now = time.time()

        # Background periodic reconnection check
        if not self._is_connected and (now - self._last_reconnect_time >= self.retry_interval):
            self._last_reconnect_time = now
            if self._connect():
                # Reconnected: invalidate last written state so desired state is forced to synchronize
                with self._lock:
                    self._last_written_state = None

        try:
            item = self._trigger_queue.get(timeout=0.05)
        except queue.Empty:
            item = None

        if item and item.get("cmd") == "STOP":
            return True

        with self._lock:
            desired = self._current_desired_state
            last_written = self._last_written_state
            failure_time = self._last_failure_time
            last_refresh = self._last_refresh_time

        needs_write = (last_written != desired)
        retry_allowed = (now - failure_time >= self.retry_interval)
        refresh_due = (
            self.refresh_interval > 0
            and not needs_write
            and self._is_connected
            and (now - last_refresh) >= self.refresh_interval
        )

        if needs_write and (item is not None or retry_allowed):
            success, reason = self._execute_write_register(desired)
            self._record_write_result(desired, success, reason, kind="change")
            if success:
                self._verify_readback(desired)
        elif refresh_due:
            # Re-assert the current value so the PLC stays synchronized (e.g. after a PLC restart)
            # and a broken link is detected within one refresh interval.
            success, reason = self._execute_write_register(desired)
            self._record_write_result(desired, success, reason, kind="refresh")
            if success:
                self._verify_readback(desired)
        return False

    def _worker_loop(self) -> None:
        """Background thread handling non-blocking network writes, binary state synchronization, and connection retries."""
        if not self.enable_real_writes and not self.simulation_mode:
            return

        try:
            self._initial_sync()
        except Exception as exc:
            logger.error(f"[PLC] Unexpected error during initial synchronization: {exc}", exc_info=True)

        last_error_log = 0.0
        while self._running:
            try:
                if self._worker_iteration():
                    break
            except Exception as exc:
                # Never let the writer thread die silently; the PLC output would stop following the condition
                now = time.time()
                with self._lock:
                    self._last_write_ok = False
                    self._last_write_error = f"Worker error: {exc}"
                    self._last_status_message = f"WORKER ERROR: {exc}"
                    self._last_failure_time = now
                if now - last_error_log >= 10.0:
                    last_error_log = now
                    logger.error(f"[PLC] Unexpected error in PLC write worker: {exc}", exc_info=True)
                time.sleep(0.2)

    def calculate_diameter_mm(self, bbox: Any) -> float:
        """
        Calculate physical diameter in mm from bounding box [x1, y1, x2, y2]
        using the calibrated pixel scale (px_per_mm = 1.538461538).
        """
        w = float(bbox[2] - bbox[0])
        h = float(bbox[3] - bbox[1])
        px_diameter = max(w, h)
        if self.calibrator is not None and hasattr(self.calibrator, "pixel_distance_to_mm"):
            try:
                return float(self.calibrator.pixel_distance_to_mm(px_diameter))
            except Exception:
                pass
        return px_diameter / self._px_per_mm

    def process_tracked_balls(self, tracked_balls: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process active tracked balls from ByteTrack:
        - Calculates physical diameter in mm for each ball using calibration.
        - Identifies qualifying balls whose calculated physical diameter is strictly greater than min_diameter_mm (40 mm).
        - Evaluates the 5-or-more qualifying ball condition for the PLC trigger.
        - Avoids double-counting the same tracked ball across video frames.

        :param tracked_balls: List of active tracked ball dictionaries from ByteTrack.
        :return: Current trigger status dictionary with total and qualifying ball counts.
        """
        total_detected, qualifying_count = self.measure_balls(tracked_balls)
        return self.process_frame_count(total_detected, qualifying_count=qualifying_count)

    def measure_balls(self, tracked_balls: List[Dict[str, Any]]) -> Tuple[int, int]:
        """
        Annotate each tracked ball with diameter_mm / qualifies_for_plc (strictly > min_diameter_mm)
        and return (total_count, qualifying_count). Does not change the trigger state machine.
        """
        qualifying_count = 0
        for ball in tracked_balls:
            bbox = ball.get("bbox", [0, 0, 0, 0])
            d_mm = self.calculate_diameter_mm(bbox)
            ball["diameter_mm"] = d_mm
            ball["qualifies_for_plc"] = (d_mm > self.min_diameter_mm)
            if d_mm > self.min_diameter_mm:
                qualifying_count += 1
        return len(tracked_balls), qualifying_count

    def _request_output_locked(self, value: int, now: float, transition: bool) -> None:
        """
        Ask the worker to write `value` (caller holds the lock). Transitions are queued immediately;
        otherwise a value that is not confirmed as written is re-queued at most once per retry_interval.
        Nothing is queued when the trigger is disabled.
        """
        if not self.enabled:
            return
        if transition:
            self._enqueue_state(value)
        elif self._last_written_state != value and (now - self._last_failure_time >= self.retry_interval):
            self._enqueue_state(value)

    def process_invalid_inspection(
        self,
        reason: str,
        ball_count: Optional[int] = None,
        qualifying_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Mark the inspection as INVALID (no current, live, valid inspection data: camera stalled,
        inference result too old, non-live input, ...). The condition cannot be confirmed, so it is
        not satisfied: the desired output becomes the documented OFF / safe value 0 and the
        confirmation debounce restarts. The state stays distinguishable from a valid FALSE via
        condition_state == "INVALID" and invalid_reason. Idempotent; safe to call every loop.
        """
        now = time.time()
        log_message: Optional[str] = None
        with self._lock:
            newly_invalid = self._inspection_valid or self._invalid_reason != reason
            self._inspection_valid = False
            self._invalid_reason = str(reason)
            self._last_total_count = None if ball_count is None else int(ball_count)
            self._last_qualifying_count = None if qualifying_count is None else int(qualifying_count)
            self._consecutive_met_frames = 0

            if self._condition_satisfied:
                self._condition_satisfied = False
                self._batch_id += 1

            if self._current_desired_state != PLC_OUTPUT_OFF:
                self._current_desired_state = PLC_OUTPUT_OFF
                self._request_output_locked(PLC_OUTPUT_OFF, now, transition=True)
            else:
                self._request_output_locked(PLC_OUTPUT_OFF, now, transition=False)

            if newly_invalid and (now - getattr(self, "_last_invalid_log_time", 0.0) >= 5.0):
                self._last_invalid_log_time = now
                log_message = (
                    f"[PLC] Inspection data INVALID ({reason}): condition cannot be evaluated; "
                    f"desired output = {PLC_OUTPUT_OFF} (condition not satisfied)"
                )
            status = self._status_locked()
        if log_message:
            logger.warning(log_message)
        return status

    def get_status(self) -> Dict[str, Any]:
        """Current trigger / condition / write status without changing any state."""
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> Dict[str, Any]:
        """Build the status dictionary (caller holds the lock)."""
        mode = self.write_mode
        last_written = self._last_written_state
        # Only LIVE and SIMULATION modes actually perform (real or simulated) writes
        confirmed = last_written if mode in ("LIVE", "SIMULATION") else None
        in_sync = (
            mode in ("LIVE", "SIMULATION")
            and self._is_connected
            and confirmed is not None
            and confirmed == self._current_desired_state
        )
        return {
            # Legacy keys (kept for compatibility)
            "status": "DISABLED" if not self.enabled else self._last_status_message,
            "connected": self._is_connected,
            "triggered": bool(self.enabled and self._current_desired_state == PLC_OUTPUT_ON),
            "output_state": last_written if last_written is not None else 0,
            "desired_state": self._current_desired_state,
            "last_written_state": last_written,
            "batch_id": self._batch_id,
            "count": self._last_total_count,
            "qualifying_count": self._last_qualifying_count,
            "min_diameter_mm": self.min_diameter_mm,
            "consecutive_met": self._consecutive_met_frames,
            "consecutive_reset": self._consecutive_reset_frames,
            "total_sent": self._total_triggers_sent,
            "total_failed": self._total_triggers_failed,
            # Authoritative condition and confirmation state
            "condition_state": self.condition_state,
            "inspection_valid": self._inspection_valid,
            "invalid_reason": self._invalid_reason,
            "desired_output": self._current_desired_state,
            "confirmed_output": confirmed,
            "write_mode": mode,
            "last_write_ok": self._last_write_ok,
            "last_write_error": self._last_write_error,
            "last_write_timestamp": self._last_write_timestamp or None,
            "last_write_attempt_timestamp": self._last_write_attempt_timestamp or None,
            "total_refresh_writes": self._total_refresh_writes,
            "readback_value": self._readback_value,
            "readback_status": self._readback_status,
            "readback_timestamp": self._readback_timestamp or None,
            "in_sync": in_sync,
            "target_count": self.target_count,
            "confirm_frames": self.confirm_frames,
            "rearm_frames": self.rearm_frames,
            "refresh_interval_sec": self.refresh_interval,
        }

    def process_frame_count(self, ball_count: int, qualifying_count: Optional[int] = None) -> Dict[str, Any]:
        """
        Main inspection evaluation called per video frame.
        GUARANTEED NON-BLOCKING (< 0.01 ms). Updates debounce counters, checks
        one-shot latch, queues trigger when 5 or more qualifying balls (>40 mm) are detected,
        and manages batch rearming.

        :param ball_count: Total number of tracked balls in current frame.
        :param qualifying_count: Number of tracked balls strictly greater than min_diameter_mm (40 mm).
                                 If None, defaults to ball_count for backward compatibility.
        :return: Current trigger status dictionary for HUD telemetry.
        """
        effective_count = qualifying_count if qualifying_count is not None else ball_count
        now = time.time()

        # The condition is always evaluated (so the dashboard shows it); PLC writes are only
        # queued when the trigger is enabled (see _request_output_locked).
        with self._lock:
            self._inspection_valid = True
            self._invalid_reason = None
            self._last_total_count = int(ball_count)
            self._last_qualifying_count = int(effective_count)

            # 1. Condition Evaluation (Target Qualifying Ball Count Reached: >= target_count balls > min_diameter_mm)
            if effective_count >= self.target_count:
                self._consecutive_reset_frames = 0
                self._consecutive_met_frames += 1

                # Quorum confirmation debounce passed
                if self._consecutive_met_frames >= self.confirm_frames:
                    if not self._condition_satisfied:
                        self._condition_satisfied = True
                        self._current_desired_state = PLC_OUTPUT_ON
                        print("[PLC] Five-ball condition reached")
                        logger.info(
                            f"[PLC] Five-ball condition reached (qualifying >{self.min_diameter_mm:.0f}mm balls: "
                            f"{effective_count}, total: {ball_count})"
                        )
                        self._request_output_locked(PLC_OUTPUT_ON, now, transition=True)
                    else:
                        self._request_output_locked(PLC_OUTPUT_ON, now, transition=False)
            else:
                # 2. Reset / Rearm Evaluation (Qualifying ball count dropped below target)
                self._consecutive_met_frames = 0
                self._consecutive_reset_frames += 1

                if self._consecutive_reset_frames >= self.rearm_frames:
                    if self._condition_satisfied:
                        self._condition_satisfied = False
                        self._current_desired_state = PLC_OUTPUT_OFF
                        self._batch_id += 1
                        print("[PLC] Five-ball condition cleared (OFF)")
                        logger.info(
                            f"[PLC] Five-ball condition cleared (qualifying: {effective_count} < {self.target_count})"
                        )
                        self._request_output_locked(PLC_OUTPUT_OFF, now, transition=True)
                    else:
                        self._request_output_locked(PLC_OUTPUT_OFF, now, transition=False)

            return self._status_locked()

    def manual_trigger(self, value: int = 1) -> bool:
        """Synchronous output write for CLI testing and diagnostics."""
        print(f"[PLC] Manual write requested: {value}")
        if self.write_mode not in ("LIVE", "SIMULATION"):
            print(f"[PLC] Manual write NOT sent: write mode is {self.write_mode} (enable real writes or simulation)")
            return False
        success, reason = self._execute_write_register(value)
        self._record_write_result(value, success, reason, kind="change")
        if success:
            with self._lock:
                self._current_desired_state = value
                self._condition_satisfied = (value == 1)
            return True
        return False

    def manual_read_register(self, address: Optional[int] = None) -> Optional[int]:
        """Read holding register for verification."""
        addr = self.register_address if address is None else address
        if not self._is_connected:
            if not self._connect():
                return None

        try:
            if self._using_pymodbus and self._pymodbus_client:
                res = _safe_pymodbus_read_holding(self._pymodbus_client, address=addr, count=1, unit_id=self.unit_id)
                if res and not (hasattr(res, "isError") and res.isError()):
                    return int(res.registers[0])
            elif self._socket_client:
                regs = self._socket_client.read_holding_registers(address=addr, count=1)
                if regs:
                    return regs[0]
        except Exception as e:
            logger.error(f"[PLC] Read error: {e}")
        return None

    def reset_latch(self) -> None:
        """Manually reset state machine and force desired state to OFF (0)."""
        with self._lock:
            self._condition_satisfied = False
            self._current_desired_state = 0
            self._consecutive_met_frames = 0
            self._consecutive_reset_frames = 0
            self._batch_id += 1
            print("[PLC] State reset to OFF (0)")
            logger.info("[PLC] State reset to OFF (0)")
            self._enqueue_state(0)


# ============================================================================
# Standalone CLI Diagnostic Runner
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Siemens S7-1200 Modbus TCP Trigger Diagnostic Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default=DEFAULT_PLC_HOST, help=f"PLC IP address (default: {DEFAULT_PLC_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PLC_PORT, help=f"Modbus Port (default: {DEFAULT_PLC_PORT})")
    parser.add_argument("--unit-id", type=int, default=DEFAULT_UNIT_ID, help=f"Unit/Slave ID (default: {DEFAULT_UNIT_ID})")
    parser.add_argument("--register", type=int, default=DEFAULT_REGISTER_ADDRESS, help=f"Holding register address (default: {DEFAULT_REGISTER_ADDRESS})")
    parser.add_argument("--value", type=int, default=DEFAULT_TRIGGER_VALUE, help=f"Output value (default: {DEFAULT_TRIGGER_VALUE})")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"Timeout in seconds (default: {DEFAULT_TIMEOUT})")
    parser.add_argument("--simulate", action="store_true", help="Simulate PLC trigger without network writes")
    parser.add_argument("--test-write", action="store_true", help="Execute single controlled trigger write (1 to register 0)")
    parser.add_argument("--test-read", action="store_true", help="Read back holding register 0")
    parser.add_argument("--simulate-stream", action="store_true", help="Simulate multi-frame ball count stream through level output")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    print("=" * 70)
    print("Siemens S7-1200 Modbus TCP Binary Output Diagnostic Tool")
    print(f"Target PLC : {args.host}:{args.port} (Unit ID: {args.unit_id})")
    print(f"Register   : Holding Register {args.register} | Output Value: {args.value}")
    print(f"Simulation : {'ACTIVE' if args.simulate else 'OFF (Real Network Mode)'}")
    print("=" * 70)

    trigger = PLCTrigger(
        host=args.host,
        port=args.port,
        unit_id=args.unit_id,
        register_address=args.register,
        trigger_value=args.value,
        timeout=args.timeout,
        simulation_mode=args.simulate
    )

    if args.test_write:
        print("\n--- Executing Controlled Test Write ---")
        ok = trigger.manual_trigger(args.value)
        return 0 if ok else 1

    elif args.test_read:
        print(f"\n--- Reading Holding Register {args.register} ---")
        val = trigger.manual_read_register()
        if val is not None:
            print(f"[SUCCESS] Holding Register {args.register} value: {val} (0x{val:04X})")
            return 0
        else:
            print(f"[ERROR] Could not read holding register {args.register}")
            return 1

    elif args.simulate_stream:
        print("\n--- Running Multi-Frame Ball Count Stream Simulation ---")
        trigger.start()
        time.sleep(0.1)

        test_counts = [
            (3, "Batch 1: 3 balls detected (Below target 5 -> Output 0)"),
            (4, "Batch 1: 4 balls detected (Below target 5 -> Output 0)"),
            (5, "Batch 1: Frame 1 with 5 balls (Debounce frame 1/3)"),
            (5, "Batch 1: Frame 2 with 5 balls (Debounce frame 2/3)"),
            (5, "Batch 1: Frame 3 with 5 balls (Condition confirmed -> OUTPUT 1)"),
            (5, "Batch 1: Frame 4 with 5 balls (Duplicate 1 -> NO WRITE)"),
            (5, "Batch 1: Frame 5 with 5 balls (Duplicate 1 -> NO WRITE)"),
            (4, "Batch 1 ending: Count drops to 4 (Debounce reset 1/3)"),
            (2, "Batch 1 ending: Count drops to 2 (Debounce reset 2/3)"),
            (0, "Pan empty: 0 balls (Debounce reset 3/3 -> OUTPUT 0)"),
            (0, "Pan empty: 0 balls (Duplicate 0 -> NO WRITE)"),
            (5, "Batch 2: Frame 1 with 5 balls"),
            (5, "Batch 2: Frame 2 with 5 balls"),
            (5, "Batch 2: Frame 3 with 5 balls (New batch confirmed -> OUTPUT 1)"),
        ]

        for cnt, desc in test_counts:
            print(f"\n>> Input: {cnt} balls | {desc}")
            res = trigger.process_frame_count(cnt)
            time.sleep(0.05)

        time.sleep(0.2)
        trigger.stop()
        print("\nSimulation stream completed.")
        return 0

    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
