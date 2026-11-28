"""
Pydantic Data Schemas for Gunny Balls Vision & PLC Inspection System.
Phase 16 — Hardened IPC Ingestion & Telemetry Contract.
"""

from typing import List, Optional, Literal, Any, Dict
from pydantic import BaseModel, Field, field_validator


class BallDetectionSchema(BaseModel):
    """Individual ball tracking item conforming to frontend contract."""
    id: int = Field(..., description="Unique persistent ByteTrack identifier")
    status: Literal["matched", "coasting"] = Field(..., description="Detector status: YOLO matched or Kalman coasting")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score")
    diameter_mm: float = Field(..., ge=0.0, description="Calibrated real-world diameter in millimeters")
    bbox: List[int] = Field(..., min_length=4, max_length=4, description="Bounding box [x1, y1, x2, y2] in pixels")
    velocity: List[float] = Field(..., min_length=2, max_length=2, description="Estimated pixel velocity vector [vx, vy]")
    qualifies: bool = Field(..., description="True if diameter_mm >= min_diameter_mm threshold")
    x: float = Field(..., description="Center coordinate X on circular pan surface")
    y: float = Field(..., description="Center coordinate Y on circular pan surface")

    @field_validator("status", mode="before")
    @classmethod
    def map_production_status(cls, v: Any) -> str:
        """
        Deliberately map production ByteTrack status 'coasting_kalman'
        to dashboard supported 'coasting' status at the integration boundary.
        """
        if v == "coasting_kalman":
            return "coasting"
        return v


class PLCTelemetrySchema(BaseModel):
    """
    Siemens S7-1200 Modbus TCP Telemetry Schema.
    Strictly separates computed conditions, Modbus network acknowledgments,
    register readbacks, and physical machine actuation feedback.
    """
    connected: bool = Field(..., description="Modbus TCP socket connection state to 192.168.10.2:502")
    host: str = Field("192.168.10.2", description="PLC IPv4 address")
    port: int = Field(502, description="Modbus TCP port")
    unit_id: int = Field(1, description="Modbus Slave / Unit ID")
    register_address: int = Field(0, description="Holding register address for binary level output")
    
    # Industrial distinction: Computed Vision Condition
    computed_trigger_condition: bool = Field(
        ...,
        description="Vision condition state: True when >= 5 qualifying balls (>40 mm) confirmed over debounce window"
    )
    
    # Industrial distinction: Last Network Write Acknowledgment
    last_acknowledged_plc_write: Optional[int] = Field(
        ...,
        description="Confirmed integer value written to holding register 0 via Modbus FC06 (1 or 0)"
    )
    
    # Industrial distinction: Register Read-Back
    register_read_back: Optional[int] = Field(
        None,
        description="Register value verified via FC03 readback; None if not polled during active inspection"
    )
    register_read_back_status: str = Field(
        "NOT_POLLED_IN_LIVE_LOOP",
        description=(
            "Read-back status: VERIFIED (FC03 read matched the written value), MISMATCH, READ_FAILED, "
            "ACTIVE_AFTER_EACH_WRITE (enabled, no read yet), NOT_POLLED_IN_LIVE_LOOP, ACTIVE, UNKNOWN"
        )
    )
    
    # Industrial distinction: Physical Machine Feedback
    physical_machine_feedback: Literal["NOT_MONITORED_BY_VISION", "UNKNOWN"] = Field(
        "NOT_MONITORED_BY_VISION",
        description="External physical actuator/sensor feedback state; not monitored by vision process"
    )
    
    duplicate_suppression_active: bool = Field(
        True,
        description="State tracking active: prevents redundant Modbus TCP write transmissions"
    )
    consecutive_met_frames: int = Field(..., description="Frames meeting quorum condition")
    consecutive_required_frames: int = Field(3, description="Debounce confirmation frame threshold")
    last_trigger_timestamp: Optional[str] = Field(None, description="ISO timestamp of last output transition")
    total_triggers_sent: int = Field(0, description="Total Modbus output write transactions executed")
    simulation_mode: bool = Field(True, description="True if operating in mock/dry-run mode")
    # Write confirmation detail (optional: older publishers do not send these)
    write_mode: Optional[str] = Field(None, description="DISABLED, DRY_RUN, SIMULATION or LIVE")
    desired_output: Optional[int] = Field(None, description="Value the condition requests (1 = condition TRUE, else 0)")
    confirmed_output: Optional[int] = Field(None, description="Last value acknowledged by the PLC (FC06 response); None = unknown")
    in_sync: Optional[bool] = Field(None, description="True if confirmed_output equals desired_output on a live connection")
    last_write_ok: Optional[bool] = Field(None, description="Result of the most recent write attempt")
    last_write_error: Optional[str] = Field(None, description="Error of the most recent failed write attempt")
    last_write_age_sec: Optional[float] = Field(None, description="Seconds since the last successful write")
    write_failures: Optional[int] = Field(None, description="Total failed write attempts")
    refresh_interval_sec: Optional[float] = Field(None, description="Periodic re-write interval of the desired value (0 = only on change)")
    status_message: Optional[str] = Field(None, description="PLC writer status message")


class InspectionStateSchema(BaseModel):
    """Authoritative inspection condition state shared by the PLC output and the dashboard."""
    condition_state: Literal["TRUE", "FALSE", "INVALID"] = Field(..., description="Debounced condition, or INVALID without current valid data")
    valid: bool = Field(..., description="True if the latest inspection data is live and fresh")
    invalid_reason: Optional[str] = Field(None, description="Why the inspection is INVALID (e.g. CAMERA_FRAMES_STALE)")
    result_age_ms: Optional[float] = Field(None, description="Age of the newest inference result since its frame was captured")
    camera_frame_age_ms: Optional[float] = Field(None, description="Time since the last camera frame was received")
    max_result_age_ms: Optional[float] = Field(None, description="Freshness limit (plc.max_result_age_ms)")
    detection_seq: Optional[int] = Field(None, description="Inference result sequence number")
    min_diameter_mm: Optional[float] = Field(None, description="Qualifying diameter threshold (strictly greater than)")
    required_balls: Optional[int] = Field(None, description="Qualifying ball count required for the condition")
    confirm_frames: Optional[int] = Field(None, description="Consecutive frames required to set the condition")
    rearm_frames: Optional[int] = Field(None, description="Consecutive frames required to clear the condition")


class PipelineMetricsSchema(BaseModel):
    """Telemetry performance metrics matching live camera & CUDA workers."""
    camera_fps: float = Field(..., description="GigE hardware acquisition frame rate")
    live_fps: float = Field(..., description="Overall presentation/display frame rate")
    ai_latency_ms: float = Field(..., description="YOLO GPU forward pass latency in ms")
    ai_fps: float = Field(..., description="Inference pipeline throughput")
    frame_age_ms: float = Field(..., description="Camera exposure to inference completion lag")
    device: str = Field("NVIDIA Orin Nano (CUDA:0)", description="Hardware acceleration platform")
    model: str = Field("YOLOv11s (final_model.pt @ 640px)", description="Active model weights and input resolution")
    resolution: str = Field("1224 x 1024 px", description="Processed frame dimensions")


class TelemetryResponseSchema(BaseModel):
    """Full telemetry payload returned by GET /api/telemetry and WebSocket stream."""
    timestamp: float = Field(..., description="Unix epoch timestamp of telemetry snapshot")
    sequence_id: int = Field(..., description="Monotonically increasing frame sequence counter")
    is_stale: bool = Field(False, description="True if telemetry age exceeds freshness threshold (250 ms)")
    input_source: Literal["HIKROBOT_GIGE", "SIMULATION_VIDEO_FALLBACK", "NO_INPUT"] = Field(
        "NO_INPUT",
        description="Physical camera vs recorded video fallback identification"
    )
    is_simulation: bool = Field(
        True,
        description="True if video fallback, mock, or synthetic simulation"
    )
    total_balls: Optional[int] = Field(..., description="Total active balls in ByteTrack tracker; None when no current valid inspection result")
    qualifying_balls: Optional[int] = Field(..., description="Number of balls with diameter > min_diameter_mm; None when no current valid inspection result")
    required_balls: int = Field(5, description="Quorum threshold for PLC ejection trigger")
    quorum_met: bool = Field(..., description="Authoritative debounced condition (inspection.condition_state == TRUE)")
    balls: List[BallDetectionSchema] = Field(default_factory=list, description="Array of detected ball items")
    plc: PLCTelemetrySchema = Field(..., description="Siemens S7-1200 Modbus TCP status and output state")
    metrics: PipelineMetricsSchema = Field(..., description="Pipeline execution rates and latencies")
    inspection: Optional[InspectionStateSchema] = Field(None, description="Authoritative condition / validity (None from older publishers)")


class InspectionSettingsSchema(BaseModel):
    """Current inspection configuration parameters and safety flags."""
    exposure_us: int = Field(35000, ge=1000, le=1000000, description="Camera exposure time in microseconds")
    gain_db: float = Field(3.0, ge=0.0, le=12.0, description="Camera analog gain in decibels")
    required_balls: int = Field(5, ge=1, le=10, description="Target quorum ball count")
    min_diameter_mm: float = Field(40.0, ge=20.0, le=60.0, description="Minimum qualifying diameter threshold")
    conf_threshold: float = Field(0.10, ge=0.05, le=0.50, description="YOLO confidence detection threshold")
    iou_threshold: float = Field(0.68, ge=0.40, le=0.90, description="NMS IoU cluster separation threshold")
    imgsz: int = Field(512, ge=320, le=1280, description="Inference image resolution (restart required to change)")
    hardware_connected: bool = Field(False, description="True if parameters are linked to physical camera/PLC")
    camera_readback_us: Optional[float] = Field(None, description="Actual confirmed camera exposure readback in microseconds")
    camera_readback_verified: Optional[bool] = Field(None, description="True if camera exposure readback matches requested value within tolerance")
    runtime_mode: Literal["MOCK_PROTOTYPE", "PRODUCTION_LOCKED", "LIVE_INTEGRATED", "VISION_OFFLINE"] = Field("MOCK_PROTOTYPE")
    pending_restart: Dict[str, Any] = Field(default_factory=dict, description="Saved values that take effect only after a vision restart (e.g. imgsz)")
    fixed_by_start_command: List[str] = Field(default_factory=list, description="Settings set by the vision start command (CLI); dashboard changes to them revert on restart")


class SettingsUpdateRequest(BaseModel):
    """Incoming payload for PATCH /api/settings requests with strict numeric validation."""
    exposure_us: Optional[int] = Field(None, ge=1000, le=1000000, description="Camera exposure time in microseconds [1000..1000000]")
    gain_db: Optional[float] = Field(None, ge=0.0, le=12.0, description="Camera analog gain in decibels [0.0..12.0]")
    required_balls: Optional[int] = Field(None, ge=1, le=10, description="Target quorum ball count [1..10]")
    min_diameter_mm: Optional[float] = Field(None, ge=20.0, le=60.0, description="Minimum qualifying diameter threshold [20.0..60.0]")
    conf_threshold: Optional[float] = Field(None, ge=0.05, le=0.50, description="YOLO confidence detection threshold [0.05..0.50]")
    iou_threshold: Optional[float] = Field(None, ge=0.40, le=0.90, description="NMS IoU cluster separation threshold [0.40..0.90]")
    imgsz: Optional[int] = Field(None, ge=320, le=1280, description="Inference image resolution [320..1280]")
    operator_confirmed: Optional[bool] = Field(True, description="Explicit operator authorization flag")

    @field_validator("gain_db", "min_diameter_mm", "conf_threshold", "iou_threshold", mode="before")
    @classmethod
    def validate_finite_floats(cls, v: Any) -> Any:
        if v is not None:
            import math
            try:
                fv = float(v)
            except (ValueError, TypeError):
                raise ValueError("Value must be a valid numeric float")
            if math.isnan(fv) or math.isinf(fv):
                raise ValueError("Non-finite values (NaN / Infinity) are strictly prohibited")
            return fv
        return v

    @field_validator("exposure_us", "required_balls", "imgsz", mode="before")
    @classmethod
    def validate_finite_integers(cls, v: Any) -> Any:
        if v is not None:
            import math
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                raise ValueError("Non-finite values (NaN / Infinity) are strictly prohibited")
            try:
                iv = int(v)
            except (ValueError, TypeError, OverflowError):
                raise ValueError("Value must be a valid integer")
            return iv
        return v

    @field_validator("imgsz")
    @classmethod
    def validate_imgsz_step(cls, v: Optional[int]) -> Optional[int]:
        if v is not None:
            if v % 32 != 0:
                raise ValueError("Image size (imgsz) must be a multiple of 32 (e.g., 320, 512, 640)")
        return v


class SettingsUpdateResponseSchema(BaseModel):
    """Structured observable confirmation returned upon PATCH /api/settings."""
    status: Literal["applied", "error", "partial_failure", "saved_pending"]
    code: Optional[str] = None
    message: Optional[str] = None
    requested: Dict[str, Any] = Field(default_factory=dict)
    confirmed: Dict[str, Any] = Field(default_factory=dict)
    readback: Optional[Dict[str, Any]] = None
    restart_required: bool = False
    hardware_connected: bool = False
    pending: Dict[str, Any] = Field(default_factory=dict, description="Stored, not applied yet (camera not connected / vision offline)")
    pending_restart: Dict[str, Any] = Field(default_factory=dict, description="Stored, applied after a controlled vision restart")
    reverts_on_restart: List[str] = Field(default_factory=list, description="Applied live, but the start command sets them again on restart")


class HealthResponseSchema(BaseModel):
    """System and service health check response."""
    status: Literal["healthy", "degraded", "offline"]
    timestamp: float
    service: str = "gunny-balls-dashboard-backend"
    version: str = "1.0.0"
    mode: str = Field(
        "MOCK_SCAFFOLDING",
        description="Operational mode: MOCK_SCAFFOLDING, IPC_SYNTHETIC, SIMULATION_FALLBACK, LIVE_INTEGRATED, WAITING_FOR_DATA, VISION_OFFLINE"
    )
    vision_engine_connected: bool
    plc_connected: bool
    camera_connected: bool


class IPCDiagnosticSchema(BaseModel):
    """Diagnostic telemetry cache and IPC consumer metrics."""
    ipc_state: str
    listening_address: str
    is_running: bool
    is_synthetic: bool
    input_source: str
    source_name: str
    total_messages_received: int
    valid_messages_received: int
    invalid_json_count: int
    invalid_schema_count: int
    rejected_stale_timestamp_count: int
    rejected_future_timestamp_count: int
    rejected_out_of_order_count: int
    rejected_duplicate_count: int
    publisher_restarts: int
    last_sequence_id: Optional[int] = None
    last_accepted_sequence_id: Optional[int] = None
    last_received_epoch: Optional[float] = None
    current_message_age_sec: Optional[float] = None
    stale_threshold_sec: float
    offline_threshold_sec: float
    max_payload_age_sec: float
    max_future_skew_sec: float
