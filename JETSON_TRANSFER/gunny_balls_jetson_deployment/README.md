# Gunny Balls Production Deployment Package

This clean deployment folder contains the production-ready vision system for Gunny Balls 5-ball detection, physical sizing, and PLC trigger confirmation.

It has been validated on recorded video (`live_demo_video.mp4`) and is engineered to deploy seamlessly to the **NVIDIA Jetson Nano** with the **HIKROBOT MV-CS050-10GC** GigE Vision camera.

---

## Architecture Overview

```
                      HIKROBOT MV-CS050-10GC
                                │
                    [ GigE Vision / GenICam ]
                                │
            ┌───────────────────┴───────────────────┐
            ▼                                       ▼
    [ HIKROBOT MVS SDK ]                [ GenTL Producer (.cti) ]
    HikrobotCamera (MvImport)           GentlCamera (Harvesters)
            │                                       │
            └───────────────────┬───────────────────┘
                                │
                        CameraBackend ABC
                       (Raw BGR Camera Frame)
                                │
                                ▼
                     GunnyBallPreprocessor
                 [ CLAHE 2.5 + Sharpen 0.8 ]
                                │
                                ▼
                     BallDetector (YOLOv11s)
                       (imgsz=640, conf=0.40)
                                │
                                ▼
                       CameraCalibrator
                  (px_per_mm = 1.5385 px/mm)
                                │
                                ▼
                       JetsonLiveDetector
             • Quorum: >= 5 balls detected
             • Physical Size: Each ball > 25.0 mm
             • Confirmation: 3 consecutive frames
             • Latch: One-Shot trigger (resets on False)
                                │
                                ▼
                       PLC / Robot Interface
```

---

## Directory Structure

```
gunny_balls_jetson_deployment/
├── models/
│   └── deployment_model/
│       └── best.pt                  # Validated trained YOLO weights
├── src/
│   ├── camera/                      # Camera adapters (MVS, GenTL, Mock)
│   │   ├── camera_interface.py
│   │   ├── hikrobot_camera.py
│   │   ├── gentl_camera.py
│   │   ├── mock_camera.py
│   │   └── threaded_camera.py
│   ├── preprocessing/
│   │   └── preprocessing.py         # Validated CLAHE + Sharpening module
│   ├── inference/
│   │   └── ball_detector.py         # YOLO detector with integrated preprocessor
│   ├── calibration/
│   │   └── camera_calibration.py    # Pixel-to-millimeter scale math
│   └── processing/
│       └── jetson_live.py           # Quorum, confirmation, and PLC trigger
├── config/
│   └── camera_config.json           # Hardware & network parameters
├── calibration/
│   └── calibration.json             # Calibration coefficients
├── requirements/
│   ├── requirements_laptop.txt      # Laptop dependencies
│   └── requirements_jetson.txt      # Jetson Nano dependencies
├── tests/
│   ├── test_camera.py               # Hardware camera discovery & benchmark
│   └── test_pipeline.py             # Unit and integration test suite
├── run.py                           # Main production entrypoint
├── README.md
└── DEPLOYMENT_GUIDE.md              # Industrial Jetson commissioning guide
```

---

## Quick Start Commands

### 1. Verification Test (No Hardware Required)
```bash
python tests/test_pipeline.py
```

### 2. Offline Video Test (Validating on Recorded Footage)
```bash
python run.py --camera video --source ../gunny_balls_video_test/input/live_demo_video.mp4
```

### 3. Production Live Run on HIKROBOT Camera (MVS SDK)
```bash
python run.py --camera mvs
```

### 4. Production Live Run via GenTL Producer (Harvester)
```bash
python run.py --camera gentl
```
