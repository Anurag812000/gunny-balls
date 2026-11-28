"""
Central Configuration Manager for Gunny Balls Vision & PLC Inspection System.

Defines strict precedence rules:
  1. CLI Arguments (explicitly passed by operator) -> Highest precedence
  2. Central Configuration File (config/system_config.json)
  3. Legacy Config Files (config/camera_config_live.json, etc.) -> Backward compatibility
  4. Hardcoded Factory Defaults -> Lowest precedence

Avoids conflicting settings and ensures zero breaking changes to existing launchers.
Handles UTF-8 BOM encoding transparently in JSON configurations.
"""

import os
import json
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger("GannyBall.Config")

# Base directory helpers
DEP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT_DIR = os.path.dirname(DEP_DIR)

# Canonical camera exposure default (35000 microseconds = 35 ms)
CANONICAL_DEFAULT_EXPOSURE_US: int = 35000

DEFAULT_SYSTEM_CONFIG: Dict[str, Any] = {
    "_metadata": {
        "system_name": "Gunny Balls Real-Time Vision & PLC Inspection System",
        "version": "1.0.0",
        "target_platform": "NVIDIA Jetson Orin Nano / Nano (Linux aarch64)",
        "description": "Central application runtime configuration with clear precedence rules: CLI args > system_config.json > legacy configs > hardcoded defaults",
    },
    "network": {
        "jetson_ssh_target": "192.168.55.1",
        "jetson_ssh_user": "vedant",
        "jetson_camera_interface": "enP8p1s0",
        "jetson_camera_ip": "192.168.10.20",
        "jetson_camera_subnet": "255.255.255.0",
        "hikrobot_camera_ip": "192.168.10.10",
        "camera_network_notes": "192.168.55.1 is the Jetson USB device mode SSH endpoint. 192.168.10.20 is the camera-facing interface. Never bridge or cross-route camera and PLC subnets without network planning.",
    },
    "camera": {
        "backend": "mvs",
        "serial_number": "DB1960724",
        "camera_ip": "192.168.10.10",
        "exposure_us": CANONICAL_DEFAULT_EXPOSURE_US,
        "gain_db": 3.0,
        "auto_exposure": False,
        "auto_gain": False,
        "timeout_ms": 1000,
        "packet_size": 1500,
        "jumbo_frames": False,
        "reconnect": True,
        "max_reconnect_attempts": 15,
        "reconnect_delay_sec": 2.0,
        "expected_fps": 23.1,
    },
    "model": {
        "model_path": "models/deployment_model/final_model.pt",
        "root_model_fallback": "final_model.pt",
        "conf_threshold": 0.10,
        "iou_threshold": 0.68,
        "imgsz": 640,
        "device": "cuda:0",
        "half_precision": False,
        "use_roi_focus": True,
        "gamma_correction": 0.85,
        "classes": {0: "ball"},
    },
    "spatial_filters": {
        "filter_config_path": "config/detection_regions_live.json",
        "pan_roi_enabled": True,
        "exclusion_zones_enabled": True,
        "geometric_filters_enabled": True,
    },
    "tracker": {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.10,
        "track_low_thresh": 0.06,
        "new_track_thresh": 0.10,
        "match_thresh": 0.80,
        "track_buffer": 30,
        "fuse_score": True,
        "max_coast_frames": 3,
        "forward_extrapolate_max_ms": 150.0,
    },
    "quorum": {
        "min_ball_count": 5,
        "confirm_consecutive_frames": 3,
        "min_ball_diameter_mm": 25.0,
    },
    "plc": {
        "mode": "modbus_tcp",
        "host": "192.168.10.2",
        "port": 502,
        "unit_id": 1,
        "register_address": 0,
        "trigger_value": 1,
        "protocol": "modbus_tcp",
        "enable_real_writes": False,
        "enable_plc_trigger": False,
        "target_count": 5,
        "min_diameter_mm": 40.0,
        "confirm_frames": 3,
        "rearm_frames": 3,
        "rearm_threshold": 4,
        "update_rate_hz": 10.0,
        "heartbeat_interval_sec": 1.0,
        "max_result_age_ms": 250.0,
        "timeout_sec": 3.0,
        "reconnect_delay_sec": 3.0,
        "data_contract_version": "1.0.0",
        "notes": "Siemens S7-1200 Modbus TCP Trigger: writes binary level value 1 (ON) to holding register address 0 (Unit ID 1) when 5 or more balls strictly larger than 40 mm are detected, and 0 (OFF) when the condition is not satisfied. Tracks last written state to prevent redundant network writes.",
    },
    "logging": {
        "level": "INFO",
        "heartbeat_interval_sec": 5.0,
        "log_to_file": False,
        "log_file_path": "reports/live_inspection.log",
    },
}


def load_json_file(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Safely load and return JSON content, or None if missing/corrupt.
    Handles UTF-8 with or without BOM transparently using utf-8-sig.
    """
    resolved_path = file_path
    if not os.path.isabs(file_path):
        candidates = [
            os.path.join(DEP_DIR, file_path),
            os.path.join(os.getcwd(), file_path),
            os.path.join(ROOT_DIR, file_path),
            os.path.abspath(file_path),
        ]
        for cand in candidates:
            if os.path.isfile(cand):
                resolved_path = cand
                break

    if os.path.isfile(resolved_path):
        try:
            with open(resolved_path, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to parse config file '{resolved_path}': {e}")
    return None


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into base dictionary without mutating base."""
    merged = base.copy()
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def get_system_config(custom_config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load active configuration following precedence:
      Central system_config.json -> Legacy camera_config_live.json -> Defaults
    """
    config = dict(DEFAULT_SYSTEM_CONFIG)

    # 1. Check legacy camera_config_live.json for legacy parameter overrides
    legacy_cam = load_json_file("config/camera_config_live.json")
    if legacy_cam:
        if "camera_ip" in legacy_cam:
            config["camera"]["camera_ip"] = legacy_cam["camera_ip"]
        if "exposure_us" in legacy_cam and legacy_cam["exposure_us"] > 0:
            config["camera"]["exposure_us"] = legacy_cam["exposure_us"]
        if "gain_db" in legacy_cam:
            config["camera"]["gain_db"] = float(legacy_cam["gain_db"])
        elif "gain" in legacy_cam:
            config["camera"]["gain_db"] = float(legacy_cam["gain"])
        if "serial_number" in legacy_cam:
            config["camera"]["serial_number"] = legacy_cam["serial_number"]
        if "timeout_ms" in legacy_cam:
            config["camera"]["timeout_ms"] = legacy_cam["timeout_ms"]

    # 2. Check central config/system_config.json (overrides legacy)
    central_path = custom_config_path or os.path.join(DEP_DIR, "config", "system_config.json")
    central_data = load_json_file(central_path)
    if central_data:
        config = deep_merge(config, central_data)

    return config


def apply_cli_overrides(config: Dict[str, Any], cli_args: Any) -> Dict[str, Any]:
    """
    Apply operator CLI arguments with HIGHEST precedence.
    Only explicit non-None values override config settings.
    """
    c = dict(config)

    # Camera overrides
    if getattr(cli_args, "camera_ip", None) is not None:
        c["camera"]["camera_ip"] = cli_args.camera_ip
    if getattr(cli_args, "exposure_us", None) is not None:
        c["camera"]["exposure_us"] = cli_args.exposure_us
    if getattr(cli_args, "gain_db", None) is not None:
        c["camera"]["gain_db"] = cli_args.gain_db

    # Inference overrides
    if getattr(cli_args, "conf", None) is not None:
        c["model"]["conf_threshold"] = cli_args.conf
    if getattr(cli_args, "iou", None) is not None:
        c["model"]["iou_threshold"] = cli_args.iou
    if getattr(cli_args, "imgsz", None) is not None:
        c["model"]["imgsz"] = cli_args.imgsz
    if getattr(cli_args, "model", None) is not None:
        c["model"]["model_path"] = cli_args.model

    # Spatial filter overrides
    if getattr(cli_args, "regions", None) is not None:
        c["spatial_filters"]["filter_config_path"] = cli_args.regions

    # PLC overrides
    if getattr(cli_args, "plc_mode", None) is not None:
        c["plc"]["mode"] = cli_args.plc_mode
    if getattr(cli_args, "plc_host", None) is not None:
        c["plc"]["host"] = cli_args.plc_host
    elif getattr(cli_args, "plc_ip", None) is not None:
        c["plc"]["host"] = cli_args.plc_ip
    if getattr(cli_args, "plc_port", None) is not None:
        c["plc"]["port"] = cli_args.plc_port
    if getattr(cli_args, "plc_unit_id", None) is not None:
        c["plc"]["unit_id"] = cli_args.plc_unit_id
    if getattr(cli_args, "plc_register", None) is not None:
        c["plc"]["register_address"] = cli_args.plc_register
    if getattr(cli_args, "plc_value", None) is not None:
        c["plc"]["trigger_value"] = cli_args.plc_value
    if getattr(cli_args, "plc_enable_writes", False):
        c["plc"]["enable_real_writes"] = True
    if getattr(cli_args, "plc_enable_trigger", False):
        c["plc"]["enable_plc_trigger"] = True
    elif getattr(cli_args, "no_plc_trigger", False):
        c["plc"]["enable_plc_trigger"] = False

    return c


def resolve_model_path(config: Dict[str, Any]) -> str:
    """Resolve model file path across deployment package and root fallbacks."""
    target = config.get("model", {}).get("model_path", "final_model.pt")
    if os.path.isabs(target) and os.path.isfile(target):
        return target

    # 1. Inside gunny_balls_jetson_deployment/
    cand_dep = os.path.join(DEP_DIR, target)
    if os.path.isfile(cand_dep):
        return cand_dep

    # 2. Direct root final_model.pt
    cand_root = os.path.join(ROOT_DIR, "final_model.pt")
    if os.path.isfile(cand_root):
        return cand_root

    # 3. deployment_model directory inside DEP_DIR
    cand_nested = os.path.join(DEP_DIR, "models", "deployment_model", "final_model.pt")
    if os.path.isfile(cand_nested):
        return cand_nested

    return cand_root
