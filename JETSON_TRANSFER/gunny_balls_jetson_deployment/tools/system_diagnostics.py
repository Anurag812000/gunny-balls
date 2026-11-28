#!/usr/bin/env python3
"""
Operator-Friendly System Diagnostics Report for Gunny Balls Vision & PLC System.

Audits runtime environment, network connectivity, camera configuration,
CUDA acceleration, YOLO model integrity, and PLC communication status.

READ-ONLY: Does NOT modify any system, network, or hardware settings.
Works on both Linux (NVIDIA Jetson) and Windows (Development Laptop).

Usage:
  python system_diagnostics.py
  python system_diagnostics.py --check-camera
  python system_diagnostics.py --check-plc
"""

import os
import sys
import json
import socket
import platform
import argparse
import subprocess
from typing import Dict, Any, List

# Ensure package root is in sys.path
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
DEP_ROOT = os.path.dirname(TOOL_DIR)
ROOT_DIR = os.path.dirname(DEP_ROOT)
if DEP_ROOT not in sys.path:
    sys.path.insert(0, DEP_ROOT)

from src.utils.config_manager import get_system_config, resolve_model_path


def get_network_interfaces() -> List[Dict[str, str]]:
    """Gather network interface IP addresses without modifying any settings."""
    interfaces = []
    is_windows = sys.platform == "win32"

    if is_windows:
        try:
            out = subprocess.check_output("ipconfig", text=True, stderr=subprocess.DEVNULL)
            current_adapter = "Unknown"
            for line in out.splitlines():
                line = line.strip()
                if line.endswith("adapter") or "adapter " in line:
                    current_adapter = line.rstrip(":")
                elif "IPv4 Address" in line or "IP Address" in line:
                    ip = line.split(":")[-1].strip()
                    interfaces.append({"adapter": current_adapter, "ip": ip})
        except Exception:
            pass
    else:
        # Linux / Jetson
        try:
            out = subprocess.check_output(["ip", "-brief", "addr"], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 3:
                    iface = parts[0]
                    state = parts[1]
                    ip = parts[2]
                    interfaces.append({"adapter": f"{iface} ({state})", "ip": ip})
        except Exception:
            pass

    return interfaces


def ping_host(host: str, timeout_sec: int = 1) -> bool:
    """Non-destructive ICMP ping check."""
    is_windows = sys.platform == "win32"
    cmd = ["ping", "-n", "1", "-w", str(timeout_sec * 1000), host] if is_windows else ["ping", "-c", "1", "-W", str(timeout_sec), host]
    try:
        res = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return res == 0
    except Exception:
        return False


def run_diagnostics(check_camera: bool = False, check_plc: bool = False) -> None:
    print("=" * 72)
    print("GUNNY BALLS VISION & PLC SYSTEM — COMPREHENSIVE DIAGNOSTICS REPORT")
    print("=" * 72)

    # 1. Platform & OS
    print("\n[1] HOST ENVIRONMENT & OPERATING SYSTEM")
    print(f"  Hostname            : {platform.node()}")
    print(f"  OS / Kernel         : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  Python Version      : {platform.python_version()} ({sys.executable})")
    print(f"  Project Root Path   : {ROOT_DIR}")
    print(f"  Deployment Dir      : {DEP_ROOT}")

    # 2. Key Python Libraries
    print("\n[2] PYTHON DEPENDENCIES & HARDWARE ACCELERATION")
    # PyTorch & CUDA
    try:
        import torch
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "N/A"
        print(f"  PyTorch Version     : {torch.__version__}")
        print(f"  CUDA GPU Available  : {'[YES] ' + gpu_name if cuda_avail else '[NO] CPU Fallback only'}")
        if cuda_avail:
            print(f"  CUDA Capability     : {torch.cuda.get_device_capability(0)}")
            print(f"  Allocated VRAM      : {torch.cuda.memory_allocated(0)/(1024**2):.1f} MB")
    except ImportError:
        print("  PyTorch             : [NOT INSTALLED]")

    # Ultralytics & OpenCV & NumPy
    for mod_name in ["ultralytics", "cv2", "numpy", "yaml"]:
        try:
            m = __import__(mod_name)
            ver = getattr(m, "__version__", "Available")
            print(f"  {mod_name:<20}: {ver}")
        except ImportError:
            print(f"  {mod_name:<20}: [NOT INSTALLED]")

    # 3. Model Weights Audit
    print("\n[3] AI MODEL WEIGHTS AUDIT")
    cfg = get_system_config()
    model_path = resolve_model_path(cfg)
    if os.path.isfile(model_path):
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"  Resolved Model Path : {model_path}")
        print(f"  Model File Status   : [PRESENT] ({size_mb:.2f} MB)")
        # Check against canonical MD5 if possible
        import hashlib
        try:
            h = hashlib.md5(open(model_path, "rb").read()).hexdigest()
            expected_md5 = "c6e15df404b29ae123d5162c5e4707db"
            match = "MATCH (Verified canonical final_model.pt)" if h == expected_md5 else "MISMATCH / DIFFERENT"
            print(f"  MD5 Checksum        : {h} [{match}]")
        except Exception:
            pass
    else:
        print(f"  Resolved Model Path : {model_path}")
        print("  Model File Status   : [MISSING] final_model.pt not found!")

    # 4. Configuration & Precedence
    print("\n[4] ACTIVE CONFIGURATION (Precedence Resolved)")
    cam_cfg = cfg.get("camera", {})
    net_cfg = cfg.get("network", {})
    model_cfg = cfg.get("model", {})
    plc_cfg = cfg.get("plc", {})

    print(f"  Camera IP (Config)  : {cam_cfg.get('camera_ip')} (Backend: {cam_cfg.get('backend')})")
    print(f"  Exposure / Gain     : {cam_cfg.get('exposure_us')} us / {cam_cfg.get('gain_db')} dB")
    print(f"  Inference imgsz     : {model_cfg.get('imgsz')} px (conf={model_cfg.get('conf_threshold')}, iou={model_cfg.get('iou_threshold')})")
    print(f"  Tracker Type        : {cfg.get('tracker', {}).get('tracker_type')} (Buffer: {cfg.get('tracker', {}).get('track_buffer')})")
    print(f"  5-Ball Quorum Rule  : >= {cfg.get('quorum', {}).get('min_ball_count')} balls for {cfg.get('quorum', {}).get('confirm_consecutive_frames')} consecutive frames")
    print(f"  PLC Mode            : {plc_cfg.get('mode')} (Writes Enabled: {plc_cfg.get('enable_real_writes')})")

    # 5. Network Interfaces & Reachability
    print("\n[5] LOCAL NETWORK INTERFACES & CONNECTIVITY")
    ifaces = get_network_interfaces()
    if ifaces:
        for ifa in ifaces:
            print(f"  Interface           : {ifa['adapter']:<30} -> IP: {ifa['ip']}")
    else:
        print("  No network interfaces could be resolved automatically.")

    print("\n  Observed Network Assignments (from system records):")
    print(f"    - Jetson SSH Access       : {net_cfg.get('jetson_ssh_target')} (user: {net_cfg.get('jetson_ssh_user')}) [USB Device Mode]")
    print(f"    - Camera Interface IP     : {net_cfg.get('jetson_camera_ip')}/24 on NIC '{net_cfg.get('jetson_camera_interface')}'")
    print(f"    - HIKROBOT Camera IP      : {cam_cfg.get('camera_ip')}")

    if check_camera:
        cam_ip = cam_cfg.get("camera_ip", "192.168.10.10")
        reachable = ping_host(cam_ip)
        print(f"  Camera Reachability Check : {'[REACHABLE] (Ping succeeded)' if reachable else '[NOT REACHABLE] (Check cable or NIC static IP)'}")
    else:
        print("  Camera Ping Test          : [NOT TESTED] (Run with --check-camera to ping)")

    # 6. PLC Status Audit
    print("\n[6] INDUSTRIAL PLC COMMUNICATION STATUS")
    plc_mode = plc_cfg.get("mode", "disabled")
    print(f"  Configured Mode     : {plc_mode.upper()}")
    print(f"  Target Endpoint     : {plc_cfg.get('host')}:{plc_cfg.get('port')}")
    print(f"  Protocol Status     : {plc_cfg.get('protocol')} (Awaiting customer PLC specification)")
    print(f"  Hardware Writes     : {'[ACTIVE]' if plc_cfg.get('enable_real_writes') else '[PROTECTED / BLOCKED] (enable_real_writes=false)'}")

    if plc_mode == "disabled":
        print("  Operational Status  : DISABLED (Vision pipeline runs without PLC output)")
    elif plc_mode == "simulated":
        print("  Operational Status  : SIMULATION (Mock output validated locally, zero physical traffic)")
    else:
        if check_plc:
            host = plc_cfg.get("host", "127.0.0.1")
            port = int(plc_cfg.get("port", 5020))
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1.0)
            try:
                sock.connect((host, port))
                sock.close()
                print(f"  Endpoint Reachability: [CONNECTED] Successfully reached {host}:{port}")
            except Exception as e:
                print(f"  Endpoint Reachability: [OFFLINE] Could not reach {host}:{port} ({e})")
        else:
            print("  Endpoint Reachability: [NOT TESTED] (Run with --check-plc to test TCP socket)")

    print("\n" + "=" * 72)
    print("END OF DIAGNOSTIC REPORT — ZERO MODIFICATIONS APPLIED")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gunny Balls Vision System Diagnostics")
    parser.add_argument("--check-camera", action="store_true", help="Ping the configured camera IP")
    parser.add_argument("--check-plc", action="store_true", help="Test socket connection to configured PLC port")
    args = parser.parse_args()

    run_diagnostics(check_camera=args.check_camera, check_plc=args.check_plc)
