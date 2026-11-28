# JETSON TRANSFER MANIFEST — PRODUCTION RUNTIME PACKAGE
**Target System:** NVIDIA Jetson Nano / Jetson Orin (Linux aarch64, JetPack 4.6+ / 5.x)  
**Package Purpose:** Clean, verified runtime replacement for the existing Jetson project  
**Creation Date:** 2026-10-09  
**Total Transferred Files:** 34 runtime files  
**Total Transferred Size:** 55.16 MB (0.05 GB)  

---

## 1. COMPLETE LIST OF TRANSFERRED FILES & SIZES

| # | File Path | File Size | Description |
| :- | :--- | :--- | :--- |
| 1 | `final_model.pt` | 19,218,643 B (18.33 MB) | Production YOLOv11s model weights (root path) |
| 2 | `run_live_camera.py` | 2,249 B (2.20 KB) | Primary production launcher (auto-selects CUDA Python) |
| 3 | `run_live.py` | 453 B (0.44 KB) | Root wrapper invoking multi-stage live inspector |
| 4 | `gunny_balls_jetson_deployment/live_camera_app_optimized.py` | 21,928 B (21.41 KB) | **Primary Phase 11 production application** |
| 5 | `gunny_balls_jetson_deployment/live_camera_app.py` | 21,371 B (20.87 KB) | Baseline live application (fallback via `--legacy`) |
| 6 | `gunny_balls_jetson_deployment/run_live.py` | 19,920 B (19.45 KB) | Multi-stage live inspection script |
| 7 | `gunny_balls_jetson_deployment/run.py` | 10,116 B (9.88 KB) | Headless industrial PLC runner |
| 8 | `gunny_balls_jetson_deployment/README.md` | 4,294 B (4.19 KB) | Production architecture reference |
| 9 | `gunny_balls_jetson_deployment/DEPLOYMENT_GUIDE.md` | 6,774 B (6.62 KB) | Jetson commissioning & systemd guide |
| 10 | `gunny_balls_jetson_deployment/calibration/calibration.json` | 117 B (0.11 KB) | Pixel-to-millimeter physical scale factor |
| 11 | `gunny_balls_jetson_deployment/config/camera_config.json` | 299 B (0.29 KB) | Baseline camera configuration |
| 12 | `gunny_balls_jetson_deployment/config/camera_config_live.json` | 305 B (0.30 KB) | Live camera settings (IP, exposure, gain, MTU) |
| 13 | `gunny_balls_jetson_deployment/config/detection_regions.json` | 1,546 B (1.51 KB) | Baseline ROI & exclusion boundaries |
| 14 | `gunny_balls_jetson_deployment/config/detection_regions_live.json` | 1,628 B (1.59 KB) | Active machine exclusion polygons & circular pan mask |
| 15 | `gunny_balls_jetson_deployment/config/tracker_config.yaml` | 1,779 B (1.74 KB) | ByteTrack tracker hyperparameters |
| 16 | `gunny_balls_jetson_deployment/models/deployment_model/final_model.pt` | 19,218,643 B (18.33 MB) | Production YOLO weights (subfolder lookup) |
| 17 | `gunny_balls_jetson_deployment/models/deployment_model/best.pt` | 19,218,643 B (18.33 MB) | Production YOLO weights alias (required by `run.py`) |
| 18 | `gunny_balls_jetson_deployment/src/__init__.py` | 31 B (0.03 KB) | Package root initializer |
| 19 | `gunny_balls_jetson_deployment/src/camera/__init__.py` | 31 B (0.03 KB) | Camera subpackage initializer |
| 20 | `gunny_balls_jetson_deployment/src/camera/camera_interface.py` | 2,493 B (2.43 KB) | `CameraBackend` abstract base class |
| 21 | `gunny_balls_jetson_deployment/src/camera/hikrobot_camera.py` | 26,982 B (26.35 KB) | HIKROBOT GigE camera driver interfacing with MVS SDK |
| 22 | `gunny_balls_jetson_deployment/src/camera/threaded_camera.py` | 5,247 B (5.12 KB) | Threaded non-blocking camera reader with zero-lag queue |
| 23 | `gunny_balls_jetson_deployment/src/camera/gentl_camera.py` | 17,448 B (17.04 KB) | GenTL / GenICam backup driver |
| 24 | `gunny_balls_jetson_deployment/src/camera/mock_camera.py` | 2,823 B (2.76 KB) | Offline mock camera adapter for testing |
| 25 | `gunny_balls_jetson_deployment/src/preprocessing/__init__.py` | 31 B (0.03 KB) | Preprocessing subpackage initializer |
| 26 | `gunny_balls_jetson_deployment/src/preprocessing/preprocessing.py` | 3,048 B (2.98 KB) | Optical preprocessor (LAB CLAHE & unsharp masking) |
| 27 | `gunny_balls_jetson_deployment/src/inference/__init__.py` | 31 B (0.03 KB) | Inference subpackage initializer |
| 28 | `gunny_balls_jetson_deployment/src/inference/ball_detector.py` | 5,703 B (5.57 KB) | YOLO detector class wrapper |
| 29 | `gunny_balls_jetson_deployment/src/processing/__init__.py` | 31 B (0.03 KB) | Processing subpackage initializer |
| 30 | `gunny_balls_jetson_deployment/src/processing/post_filters.py` | 7,409 B (7.24 KB) | `DetectionFilterManager`: exclusion zones, ROI, geometry |
| 31 | `gunny_balls_jetson_deployment/src/processing/tracker.py` | 7,670 B (7.49 KB) | ByteTrack tracker wrapper with `DetectionBatch` |
| 32 | `gunny_balls_jetson_deployment/src/processing/jetson_live.py` | 9,696 B (9.47 KB) | 5-ball quorum confirmation and PLC trigger logic |
| 33 | `gunny_balls_jetson_deployment/src/calibration/__init__.py` | 16 B (0.02 KB) | Calibration subpackage initializer |
| 34 | `gunny_balls_jetson_deployment/src/calibration/camera_calibration.py` | 6,967 B (6.80 KB) | Pixel-to-millimeter physical sizing logic |

---

## 2. PRODUCTION MODEL VERIFICATION

- **Model File:** `final_model.pt`
- **File Size:** `19,218,643 bytes` (18.33 MB)
- **MD5 Checksum:** `c6e15df404b29ae123d5162c5e4707db`
- **SHA256 Checksum:** `ff0ee1cc81dfb7815d7246ab26960a05bf9cd0d115b201307037fe8c2eab1831`
- **Master vs Transfer Checksum Match:** **100% IDENTICAL (Verified)**

---

## 3. RUNTIME DEPENDENCY TREE

```
run_live_camera.py (Entry Launcher)
└── launches: gunny_balls_jetson_deployment/live_camera_app_optimized.py
    ├── loads: final_model.pt (YOLOv11s single-class ball weights @ 960px)
    ├── loads: config/detection_regions_live.json (Post-filtering zones & circular pan mask)
    ├── imports: src.camera.hikrobot_camera.HikrobotCamera (MVS SDK driver)
    │   └── interfaces: /opt/MVS/lib/aarch64/libMvCameraControl.so
    ├── imports: src.camera.threaded_camera.ThreadedCameraReader (latest-frame queue)
    ├── imports: src.processing.post_filters.DetectionFilterManager
    ├── imports: src.processing.tracker.DetectionBatch
    ├── imports: ultralytics.trackers.byte_tracker.BYTETracker
    └── executes:
        ├── Gamma LUT Preprocessor (256-byte table, gamma=0.85, <1.0 ms)
        ├── Pelletizer Pan ROI Spatial Cropping ([150, 80] to [2380, 2020])
        ├── Asynchronous YOLO Forward Pass (conf=0.10, iou=0.68)
        ├── Coordinate Remapping back to 2448x2048 space
        ├── Machine Exclusion Zone Filtering
        └── Enhanced ByteTrack with 3-Frame Kalman Coasting
```

---

## 4. PRODUCTION ENTRY POINTS & COMMANDS

### Primary Entry Point (Recommended)
From project root (`/opt/gunny_balls` or transfer root):
```bash
python3 run_live_camera.py
```

### With Explicit Camera & Sensitivity Arguments
```bash
python3 run_live_camera.py --camera-ip 192.168.10.10 --exposure-us 35000 --gain-db 3.0 --conf 0.10 --iou 0.68
```

### Direct Script Execution
```bash
cd gunny_balls_jetson_deployment
python3 live_camera_app_optimized.py --camera-ip 192.168.10.10 --exposure-us 35000 --gain-db 3.0 --conf 0.10 --iou 0.68
```

### Headless Production Service (Systemd)
```bash
python3 /opt/gunny_balls/gunny_balls_jetson_deployment/run.py --camera mvs --live-plc --no-display
```

---

## 5. RUNTIME CONFIGURATION FILES

1. `gunny_balls_jetson_deployment/config/detection_regions_live.json` — 2 machine exclusion polygons, circular pan ROI mask ($cx=1260, cy=1050, r=990$), min ball area ($450\text{ px}^2$).
2. `gunny_balls_jetson_deployment/config/camera_config_live.json` — Hardware parameters: static IP `192.168.10.10`, exposure $35,000\ \mu\text{s}$, gain $3.0\text{ dB}$, GenTL producer `/opt/MVS/lib/aarch64/MvProducerGEV.cti`.
3. `gunny_balls_jetson_deployment/config/tracker_config.yaml` — ByteTrack track buffer (30 frames), match threshold (0.80).
4. `gunny_balls_jetson_deployment/calibration/calibration.json` — Calibration scale factor: $1.5385\text{ px/mm}$.

---

## 6. CAMERA & TRACKER MODULES

- **Camera Backend:** `src/camera/hikrobot_camera.py` (MVS SDK) + `src/camera/gentl_camera.py` (GenTL producer fallback) + `src/camera/threaded_camera.py` (latest-frame queue).
- **Tracker Backend:** `src/processing/tracker.py` + `ultralytics.trackers.byte_tracker.BYTETracker` + custom 3-frame Kalman coasting state machine.

---

## 7. FILES DELIBERATELY EXCLUDED & JUSTIFICATION

| Excluded Category | Example Files | Justification |
| :--- | :--- | :--- |
| **Old Checkpoints** | `best_previous_v1.pt` | Old v1 checkpoint (18.36 MB). Not loaded by production code. |
| **Offline Wheels / Debs** | `torch-2.8.0*.whl`, `jetson_offline_debs/*.deb` | Jetson already has working Python/CUDA/PyTorch/Ultralytics installed. |
| **Raw & Replay Videos** | `Raw_Camera_Feed_*.avi`, `*.mp4` | Large evaluation media (>2.3 GB) not required for live operation. |
| **Diagnostic Crops & Runs** | `diagnostics/`, `reports/final_live_detection/` | Phase 11 experimental audit crops and HTML galleries. |
| **Evaluation Harness** | `gunny_balls_video_test/` | Offline video evaluation harness. |
| **Hardware Test Suite** | `tests/test_camera.py`, `test_pipeline.py`, `camera_test_frame.jpg` | Offline unit tests; not required for runtime execution. |
| **Export Utilities** | `tools/export_tensorrt.py`, `view_*.py` | Maintenance utilities; not required for live camera operation. |
| **Stream Recorder** | `record_raw_feed.py`, `record_live_camera.py` | Offline stream recording scripts. |
| **Requirements Specs** | `requirements/requirements_*.txt` | Jetson environment already provisioned. |
| **Bytecode Caches** | `__pycache__/`, `*.pyc` | Jetson Python automatically compiles bytecode upon startup. |

---

## 8. EXPECTED JETSON DIRECTORY STRUCTURE

When extracted or copied to `/opt/gunny_balls` (or the existing Jetson project path):

```
/opt/gunny_balls/
├── final_model.pt
├── run_live_camera.py
├── run_live.py
├── JETSON_TRANSFER_MANIFEST.md
├── TRANSFER_READY.md
└── gunny_balls_jetson_deployment/
    ├── live_camera_app_optimized.py   <-- PRODUCTION ENTRYPOINT
    ├── live_camera_app.py             <-- LEGACY FALLBACK
    ├── run_live.py                    <-- MULTI-STAGE RUNNER
    ├── run.py                         <-- PLC RUNNER
    ├── README.md
    ├── DEPLOYMENT_GUIDE.md
    ├── calibration/
    │   └── calibration.json
    ├── config/
    │   ├── camera_config.json
    │   ├── camera_config_live.json
    │   ├── detection_regions.json
    │   ├── detection_regions_live.json
    │   └── tracker_config.yaml
    ├── models/
    │   └── deployment_model/
    │       ├── final_model.pt
    │       └── best.pt
    └── src/
        ├── __init__.py
        ├── calibration/
        │   ├── __init__.py
        │   └── camera_calibration.py
        ├── camera/
        │   ├── __init__.py
        │   ├── camera_interface.py
        │   ├── gentl_camera.py
        │   ├── hikrobot_camera.py
        │   ├── mock_camera.py
        │   └── threaded_camera.py
        ├── inference/
        │   ├── __init__.py
        │   └── ball_detector.py
        ├── preprocessing/
        │   ├── __init__.py
        │   └── preprocessing.py
        └── processing/
            ├── __init__.py
            ├── jetson_live.py
            ├── post_filters.py
            └── tracker.py
```
