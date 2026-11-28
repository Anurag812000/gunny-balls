"""
Versioned Detection Data Contract for PLC Communication.

Defines the formal data interchange format between the Jetson Vision Pipeline
and external Industrial PLC controllers.
"""

import time
import json
import math
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Tuple, Optional


@dataclass
class BallDetectionItem:
    """Individual detected/tracked ball representation."""
    track_id: int
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    center_x: float
    center_y: float
    diameter_px: float
    status: str = "matched"  # "matched" (YOLO detected) or "coasting_kalman"
    velocity_x: float = 0.0
    velocity_y: float = 0.0

    def validate(self, max_w: int = 2448, max_h: int = 2048) -> Tuple[bool, str]:
        """Validate bounding box and coordinates against physical camera bounds."""
        for name, val in [
            ("x1", self.x1), ("y1", self.y1), ("x2", self.x2), ("y2", self.y2),
            ("center_x", self.center_x), ("center_y", self.center_y)
        ]:
            if math.isnan(val) or math.isinf(val):
                return False, f"Invalid {name}: NaN or Inf detected."

        if not (0.0 <= self.x1 <= self.x2 <= float(max_w)):
            return False, f"X coordinates out of bounds: [{self.x1}, {self.x2}] vs [0, {max_w}]"
        if not (0.0 <= self.y1 <= self.y2 <= float(max_h)):
            return False, f"Y coordinates out of bounds: [{self.y1}, {self.y2}] vs [0, {max_h}]"
        if not (0.0 <= self.confidence <= 1.0):
            return False, f"Confidence {self.confidence} out of range [0.0, 1.0]"

        return True, "OK"


@dataclass
class DetectionDataContract:
    """
    Formal Versioned Data Packet sent from Jetson to Industrial PLC.
    Version: 1.0.0
    """
    version: str = "1.0.0"
    sequence_id: int = 0
    heartbeat_count: int = 0
    capture_timestamp: float = 0.0      # Unix timestamp of camera exposure
    inference_timestamp: float = 0.0    # Unix timestamp of AI completion
    publication_timestamp: float = field(default_factory=time.time)
    is_valid: bool = True
    quorum_met: bool = False            # True when >= 5 valid balls in pan
    total_ball_count: int = 0           # All balls in tracking
    yolo_matched_count: int = 0         # High-confidence detector matched
    kalman_coasting_count: int = 0      # Transient coasting tracks
    balls: List[BallDetectionItem] = field(default_factory=list)
    image_width: int = 2448
    image_height: int = 2048
    inference_latency_ms: float = 0.0
    frame_age_ms: float = 0.0

    def validate(self) -> Tuple[bool, str]:
        """Verify contract data integrity prior to transmission."""
        if not self.version:
            return False, "Missing contract version string."
        if self.sequence_id < 0:
            return False, "Negative sequence ID."
        if self.total_ball_count < 0:
            return False, "Negative ball count."

        for idx, ball in enumerate(self.balls):
            ok, msg = ball.validate(self.image_width, self.image_height)
            if not ok:
                return False, f"Ball #{idx} (Track {ball.track_id}) validation failed: {msg}"

        return True, "OK"

    def is_stale(self, max_age_ms: float = 250.0) -> bool:
        """
        Check if the data packet exceeds the acceptable freshness threshold.
        Prevents buffered or queued detections from being represented as current.
        """
        now = time.time()
        ref_time = self.capture_timestamp if self.capture_timestamp > 0 else self.publication_timestamp
        age_ms = (now - ref_time) * 1000.0
        return age_ms > max_age_ms

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize to compact JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    def to_modbus_registers(self) -> List[int]:
        """
        Map key detection metrics to standard 16-bit Modbus Holding Registers.
        Designed for PLC controllers without complex JSON parsing capability.

        Standard Register Layout (Base 40001 / Offset 0..19):
          Reg 0: Protocol Version (Major << 8 | Minor) -> 0x0100 (v1.0)
          Reg 1: Heartbeat Counter (0..65535, rolls over)
          Reg 2: Sequence Number (0..65535, rolls over)
          Reg 3: Status Bitmask:
                 Bit 0: Detection Valid (1=Valid, 0=Fault/Offline)
                 Bit 1: 5-Ball Quorum Met (1=Yes, 0=No)
                 Bit 2: Stale Data Warning
                 Bit 3: Camera Connected
          Reg 4: Total Ball Count (0..50)
          Reg 5: YOLO Matched Count (0..50)
          Reg 6: Kalman Coasting Count (0..50)
          Reg 7: Inference Latency (ms, integer)
          Reg 8: Frame Age (ms, integer)
          Reg 9: Primary Ball 1 Track ID
          Reg 10: Primary Ball 1 Center X (scaled: native px / 2 -> 0..1224)
          Reg 11: Primary Ball 1 Center Y (scaled: native px / 2 -> 0..1024)
          Reg 12: Primary Ball 2 Track ID
          Reg 13: Primary Ball 2 Center X
          Reg 14: Primary Ball 2 Center Y
          Reg 15: Primary Ball 3 Track ID
          Reg 16: Primary Ball 3 Center X
          Reg 17: Primary Ball 3 Center Y
          Reg 18: Reserved
          Reg 19: Checksum / CRC16-lower
        """
        registers = [0] * 20

        # Reg 0: Version 1.0 -> 0x0100
        registers[0] = 0x0100

        # Reg 1: Heartbeat counter
        registers[1] = int(self.heartbeat_count) & 0xFFFF

        # Reg 2: Sequence ID
        registers[2] = int(self.sequence_id) & 0xFFFF

        # Reg 3: Status Bitmask
        status_flags = 0
        if self.is_valid:
            status_flags |= 0x0001
        if self.quorum_met:
            status_flags |= 0x0002
        if self.is_stale(250.0):
            status_flags |= 0x0004
        status_flags |= 0x0008  # Camera connected flag
        registers[3] = status_flags

        # Reg 4, 5, 6: Ball counts
        registers[4] = min(self.total_ball_count, 255)
        registers[5] = min(self.yolo_matched_count, 255)
        registers[6] = min(self.kalman_coasting_count, 255)

        # Reg 7, 8: Timing metrics
        registers[7] = min(int(round(self.inference_latency_ms)), 65535)
        registers[8] = min(int(round(self.frame_age_ms)), 65535)

        # Reg 9..17: Top 3 balls center positions (scaled / 2 to fit within standard int)
        for i, b in enumerate(self.balls[:3]):
            offset = 9 + (i * 3)
            registers[offset] = int(b.track_id) & 0xFFFF
            registers[offset + 1] = int(round(b.center_x / 2.0)) & 0xFFFF
            registers[offset + 2] = int(round(b.center_y / 2.0)) & 0xFFFF

        # Reg 19: Simple modulo checksum of registers 0..18
        registers[19] = sum(registers[:19]) & 0xFFFF

        return registers

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DetectionDataContract":
        """Reconstruct contract from dictionary."""
        balls_data = data.pop("balls", [])
        balls = [BallDetectionItem(**b) if isinstance(b, dict) else b for b in balls_data]
        return cls(balls=balls, **data)

    @classmethod
    def from_json(cls, json_str: str) -> "DetectionDataContract":
        """Reconstruct contract from JSON string."""
        return cls.from_dict(json.loads(json_str))
