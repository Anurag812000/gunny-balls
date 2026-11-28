# NVIDIA Jetson Nano Industrial Deployment Guide
## Gunny Balls 5-Ball Detection & PLC Trigger Pipeline

This document details the step-by-step procedures for transferring, installing, commissioning, and running the validated vision inspection pipeline on an **NVIDIA Jetson Nano** with the **HIKROBOT MV-CS050-10GC** industrial GigE Vision camera.

---

## 1. System Specifications & Pre-requisites

### Target Hardware
- **Processor Board:** NVIDIA Jetson Nano Developer Kit (4GB B01) or Production Carrier Board
- **Operating System:** NVIDIA JetPack 4.6.1+ (L4T R32.7.x / Ubuntu 18.04 LTS aarch64) or JetPack 5.x (Ubuntu 20.04 LTS aarch64)
- **Power Supply:** 5V 4A DC barrel jack (ensure power jumper J48 is closed for 10W/15W performance mode)
- **Network Interface:** Gigabit Ethernet (RJ45 Cat6) with MTU 9000 (Jumbo Frames enabled)
- **Camera:** HIKROBOT MV-CS050-10GC (5.0 Megapixel Color GigE Vision CMOS)

---

## 2. Transferring the Deployment Package to Jetson Nano

Transfer the entire tested `gunny_balls_jetson_deployment` folder from your Windows laptop to the Jetson Nano via `scp`, `rsync`, or USB drive.

### Via SCP (over local network)
```bash
# From Windows PowerShell / Command Prompt:
scp -r gunny_balls_jetson_deployment user@192.168.10.50:/home/user/
```

### On the Jetson Nano:
Move the folder to the production deployment path:
```bash
sudo mv /home/user/gunny_balls_jetson_deployment /opt/gunny_balls
sudo chown -R $USER:$USER /opt/gunny_balls
cd /opt/gunny_balls
```

---

## 3. Jetson Nano Environment & Dependency Setup

> **CRITICAL WARNING:** Do **NOT** run `pip install torch` from PyPI on Jetson Nano. PyPI provides x86_64 binaries or incompatible source builds. You must use NVIDIA's official aarch64 PyTorch wheels.

### Step 3.1: Install System Libraries
```bash
sudo apt-get update
sudo apt-get install -y python3-pip libopenblas-base libopenmpi-dev \
    libjpeg-dev zlib1g-dev libpython3-dev libavcodec-dev libavformat-dev libswscale-dev
```

### Step 3.2: Install NVIDIA PyTorch Wheel (JetPack 4.6.x)
```bash
# For Python 3.6 (JetPack 4.6 default):
wget https://nvidia.box.com/shared/static/p57jwntv436lfrd78inrnvko0qhrpwxi.whl -O torch-1.10.0-cp36-cp36m-linux_aarch64.whl
pip3 install torch-1.10.0-cp36-cp36m-linux_aarch64.whl

# Install torchvision matching PyTorch 1.10:
sudo apt-get install -y git
git clone --branch v0.11.1 https://github.com/pytorch/vision torchvision
cd torchvision
export BUILD_VERSION=0.11.1
python3 setup.py install --user
cd ..
```

### Step 3.3: Install Python Dependencies
```bash
pip3 install -r requirements/requirements_jetson.txt
```

### Step 3.4: Install HIKROBOT MVS SDK for Linux ARM64
1. Download the **MVS Linux aarch64 SDK** package from HIKROBOT's official portal.
2. Install the Debian package:
   ```bash
   sudo dpkg -i MVS-*.aarch64.deb
   ```
3. Verify that `/opt/MVS/lib/aarch64` exists.
4. Export the GenTL environment variable in `~/.bashrc`:
   ```bash
   echo "export GENICAM_GENTL64_PATH=/opt/MVS/lib/aarch64" >> ~/.bashrc
   source ~/.bashrc
   ```

---

## 4. Gigabit Ethernet & Network Configuration

Reliable industrial GigE Vision transmission requires optimized networking buffers and Jumbo Frames.

### Step 4.1: Configure Static IP on Jetson NIC
Configure the Jetson's Ethernet port (e.g., `eth0`) to a static IP on the camera subnet:
- **Jetson IP:** `192.168.10.100`
- **Subnet Mask:** `255.255.255.0`
- **Camera IP:** `192.168.10.10`

### Step 4.2: Enable Jumbo Frames (MTU 9000)
```bash
sudo ip link set dev eth0 mtu 9000
```
To persist across reboots, add `mtu: 9000` to `/etc/netplan/01-netcfg.yaml`.

### Step 4.3: Expand Kernel Socket Receive Buffers
GigE Vision streaming drops packets if system receive buffers are too small:
```bash
sudo sysctl -w net.core.rmem_max=33554432
sudo sysctl -w net.core.rmem_default=33554432
sudo sysctl -w net.core.wmem_max=33554432
sudo sysctl -w net.core.wmem_default=33554432
```
Add these entries to `/etc/sysctl.conf` to make them permanent.

---

## 5. Camera-Side Hardware Settings vs Software Preprocessing

While the laptop validation established software enhancement (CLAHE + Sharpening), the physical HIKROBOT camera should also be configured with optimal sensor parameters to maximize raw signal quality:

| Parameter | Camera Hardware Value | Description |
| :--- | :--- | :--- |
| **Exposure Time** | `35,000` $\mu$s (35 ms) | Default hardware exposure time configured across system |
| **Gain** | `3.0` to `5.0` dB | Moderate analog gain to boost shadows without excessive sensor noise |
| **Pixel Format** | `BayerRG8` or `RGB8Packed` | 24-bit color representation |
| **Trigger Mode** | `Continuous` (Freerun) or `Line1` | Line trigger if external photo-eye sensor is used |
| **Packet Size** | `9000` bytes | Jumbo frames matching network MTU |
| **Packet Delay** | `1000` ticks | Avoids NIC buffer overrun |

---

## 6. TensorRT Engine Optimization (Jetson Nano Acceleration)

To achieve maximum throughput (25+ FPS) on the Jetson Nano GPU:

1. Convert `best.pt` to an optimized TensorRT engine directly on the Jetson:
   ```bash
   yolo export model=models/deployment_model/best.pt format=engine imgsz=640 half=True device=0
   ```
2. The export generates `models/deployment_model/best.engine`.
3. Run the pipeline with the engine:
   ```bash
   python3 run.py --camera mvs --model models/deployment_model/best.engine
   ```

---

## 7. System Verification & Production Launch

### Step 7.1: Run Verification Tests
```bash
python3 tests/test_pipeline.py
```

### Step 7.2: Run Camera Discovery Test
```bash
python3 tests/test_camera.py --camera mvs --discover
```

### Step 7.3: Run Camera 100-Frame Benchmark
```bash
python3 tests/test_camera.py --camera mvs --frames 100
```

### Step 7.4: Launch Live Inspection Pipeline
```bash
# Production Launch (Canonical Phase 11 Entrypoint):
# Headless production launch with canonical 35000 us exposure:
python3 main.py --camera-ip 192.168.10.10 --exposure-us 35000 --gain-db 3.0 --conf 0.10 --iou 0.68 --imgsz 512 --enable-telemetry

# Production with PLC writes enabled (requires physical PLC at 192.168.10.2:502):
python3 main.py --camera-ip 192.168.10.10 --exposure-us 35000 --gain-db 3.0 --conf 0.10 --iou 0.68 --imgsz 512 --plc-host 192.168.10.2 --plc-port 502 --plc-enable-trigger --plc-enable-writes --enable-telemetry

# Legacy Phase 10 Diagnostic Entrypoint (Historical reference only):
# python3 run.py --camera mvs
# python3 run.py --camera mvs --live-plc
```

---

## 8. Headless Systemd Production Service Setup (`main.service`)

> **CRITICAL: SINGLE VISION LAUNCHER RULE (PREVENT DUAL CAMERA CONTENTION)**  
> The HIKROBOT GigE camera (`192.168.10.10`) permits only a single client connection.  
> You must run **EITHER** the headless systemd service (`main.service`) **OR** the desktop autostart entry (`gunny-balls-vision.desktop`), **NEVER BOTH**.  
> If using `main.service`, ensure `gunny-balls-vision.desktop` is removed from `~/.config/autostart/`.

The canonical production systemd service unit provided in this repository is `main.service`.

### Deployment Profiles

Before installing the service, identify your Jetson target profile:
- **Profile A (Repository Default):** User `vedant`, Working Directory `/home/vedant/JETSON_TRANSFER`, Python interpreter `/home/vedant/yolo-env/bin/python`.
- **Profile B (Canonical System Opt Path):** User `$USER` (or `jetson`), Working Directory `/opt/gunny_balls`, Python interpreter `/usr/bin/python3` (or target virtualenv).

### Installation & Management

1. Copy the unit file to `/etc/systemd/system/main.service`:
   ```bash
   # If deploying under Profile A (/home/vedant/JETSON_TRANSFER):
   sudo cp /home/vedant/JETSON_TRANSFER/main.service /etc/systemd/system/main.service

   # Or if deploying under Profile B (/opt/gunny_balls):
   sudo cp /opt/gunny_balls/main.service /etc/systemd/system/main.service
   # Adjust paths and user/group if using Profile B:
   sudo sed -i "s|/home/vedant/JETSON_TRANSFER|/opt/gunny_balls|g" /etc/systemd/system/main.service
   sudo sed -i "s|User=vedant|User=$USER|g" /etc/systemd/system/main.service
   sudo sed -i "s|Group=vedant|Group=$USER|g" /etc/systemd/system/main.service
   sudo sed -i "s|/home/vedant/yolo-env/bin/python|/usr/bin/python3|g" /etc/systemd/system/main.service
   ```

2. Reload systemd daemon:
   ```bash
   sudo systemctl daemon-reload
   ```

3. Enable and start the production service:
   ```bash
   sudo systemctl enable main.service
   sudo systemctl start main.service
   sudo systemctl status main.service
   ```

4. Inspect live logs:
   ```bash
   journalctl -u main.service -f
   ```

5. Stop and Disable (Rollback / Maintenance):
   ```bash
   sudo systemctl stop main.service
   sudo systemctl disable main.service
   ```

