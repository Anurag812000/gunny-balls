"""
Mock data and state generators for Gunny Balls Dashboard Backend Scaffolding.
Provides clearly labeled mock telemetry and configurations without touching hardware.
"""

import time
import math
from typing import List
from .schemas import (
    BallDetectionSchema,
    PLCTelemetrySchema,
    PipelineMetricsSchema,
    TelemetryResponseSchema,
    InspectionSettingsSchema,
)

# Active local mock inspection settings
MOCK_SETTINGS = InspectionSettingsSchema(
    exposure_us=35000,
    gain_db=3.0,
    required_balls=5,
    min_diameter_mm=40.0,
    conf_threshold=0.10,
    iou_threshold=0.68,
    imgsz=512,
    hardware_connected=False,
    camera_readback_us=35000.0,
    camera_readback_verified=True,
    runtime_mode="MOCK_PROTOTYPE",
)

# Baseline balls rolling inside circular pelletizer pan
BASE_BALLS_DATA = [
    {
        "id": 101,
        "status": "matched",
        "confidence": 0.94,
        "diameter_mm": 44.8,
        "angle": 0.4,
        "radius": 110.0,
        "speed": 0.04,
    },
    {
        "id": 102,
        "status": "matched",
        "confidence": 0.91,
        "diameter_mm": 42.5,
        "angle": 1.5,
        "radius": 140.0,
        "speed": -0.03,
    },
    {
        "id": 103,
        "status": "matched",
        "confidence": 0.88,
        "diameter_mm": 41.2,
        "angle": 2.8,
        "radius": 90.0,
        "speed": 0.05,
    },
    {
        "id": 104,
        "status": "matched",
        "confidence": 0.96,
        "diameter_mm": 45.6,
        "angle": 3.9,
        "radius": 130.0,
        "speed": -0.04,
    },
    {
        "id": 105,
        "status": "coasting",
        "confidence": 0.82,
        "diameter_mm": 40.8,
        "angle": 5.1,
        "radius": 120.0,
        "speed": 0.03,
    },
    {
        "id": 106,
        "status": "matched",
        "confidence": 0.76,
        "diameter_mm": 33.4,  # Undersized (< 40mm)
        "angle": 0.9,
        "radius": 80.0,
        "speed": -0.05,
    },
]


def generate_mock_telemetry(sequence_id: int) -> TelemetryResponseSchema:
    """
    Generate an updated mock telemetry frame simulating realistic ball motion,
    debounced quorum calculation, and S7-1200 Modbus write acknowledgment.
    """
    now = time.time()
    pan_cx = 300.0
    pan_cy = 270.0
    px_per_mm = 1.5384615

    balls: List[BallDetectionSchema] = []
    qualifying_count = 0

    for item in BASE_BALLS_DATA:
        # Update angular position around pan center
        current_angle = item["angle"] + (sequence_id * item["speed"])
        cx = pan_cx + math.cos(current_angle) * item["radius"]
        cy = pan_cy + math.sin(current_angle) * item["radius"]

        box_size = item["diameter_mm"] * px_per_mm
        half_box = box_size / 2.0
        x1 = int(round(cx - half_box))
        y1 = int(round(cy - half_box))
        x2 = int(round(cx + half_box))
        y2 = int(round(cy + half_box))

        vx = round(-math.sin(current_angle) * item["radius"] * item["speed"], 2)
        vy = round(math.cos(current_angle) * item["radius"] * item["speed"], 2)

        qualifies = item["diameter_mm"] >= MOCK_SETTINGS.min_diameter_mm
        if qualifies:
            qualifying_count += 1

        balls.append(
            BallDetectionSchema(
                id=item["id"],
                status=item["status"],
                confidence=item["confidence"],
                diameter_mm=item["diameter_mm"],
                bbox=[x1, y1, x2, y2],
                velocity=[vx, vy],
                qualifies=qualifies,
                x=round(cx, 1),
                y=round(cy, 1),
            )
        )

    quorum_met = qualifying_count >= MOCK_SETTINGS.required_balls
    output_state = 1 if quorum_met else 0

    plc_telemetry = PLCTelemetrySchema(
        connected=True,
        host="192.168.10.2",
        port=502,
        unit_id=1,
        register_address=0,
        computed_trigger_condition=quorum_met,
        last_acknowledged_plc_write=output_state,
        register_read_back=None,
        register_read_back_status="NOT_POLLED_IN_LIVE_LOOP",
        physical_machine_feedback="NOT_MONITORED_BY_VISION",
        duplicate_suppression_active=True,
        consecutive_met_frames=3 if quorum_met else 0,
        consecutive_required_frames=3,
        last_trigger_timestamp="2026-10-13 20:00:14.281",
        total_triggers_sent=142 if quorum_met else 141,
        simulation_mode=True,
    )

    metrics = PipelineMetricsSchema(
        camera_fps=23.1,
        live_fps=23.1,
        ai_latency_ms=18.4,
        ai_fps=38.6,
        frame_age_ms=4.8,
        device="NVIDIA Orin Nano (CUDA:0)",
        model="YOLOv11s (final_model.pt @ 640px)",
        resolution="1224 x 1024 px",
    )

    return TelemetryResponseSchema(
        timestamp=now,
        sequence_id=sequence_id,
        is_stale=False,
        input_source="NO_INPUT",
        is_simulation=True,
        total_balls=len(balls),
        qualifying_balls=qualifying_count,
        required_balls=MOCK_SETTINGS.required_balls,
        quorum_met=quorum_met,
        balls=balls,
        plc=plc_telemetry,
        metrics=metrics,
    )
