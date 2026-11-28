# NVIDIA Jetson Production Service Setup Guide

This guide describes how to configure, install, and manage the **Gunny Balls Real-Time Vision System** as an autonomous systemd service on NVIDIA Jetson.

---

## 1. Prerequisites on NVIDIA Jetson

### A. Deployment Location & Target Profiles
Identify which deployment profile matches your Jetson configuration:

- **Profile A (Canonical Production Layout — Recommended):**
  - Path: `/home/vedant/JETSON_TRANSFER`
  - User / Group: `vedant` / `vedant`
  - Vision Environment: `/home/vedant/yolo-env/bin/python`
  - Dashboard Environment: `/home/vedant/JETSON_TRANSFER/dashboard/backend/.venv`
  - *Note: `main.service` and `gunny-dashboard.service` are pre-configured out-of-the-box for Profile A.*
  - **Archive Extraction to Profile A:**
    ```bash
    # Extract release archive directly into /home/vedant/
    tar -xzf gunny_balls_jetson_release.tar.gz -C /home/vedant/
    ```
  - **Compatibility Symlink for Profile B & Desktop Entry:**
    Create a system symlink so any tool or launcher referencing `/opt/gunny_balls` (such as `gunny-balls-vision.desktop`) seamlessly resolves:
    ```bash
    sudo ln -sfn /home/vedant/JETSON_TRANSFER /opt/gunny_balls
    ```

- **Profile B (Standalone System Opt Path):**
  - Path: `/opt/gunny_balls`
  - User / Group: `$USER` / `$USER` (e.g., `jetson`)
  - Python Environment: `/usr/bin/python3` (or dedicated venv)
  - If deploying standalone to `/opt/gunny_balls` without `/home/vedant`:
    ```bash
    sudo mkdir -p /opt/gunny_balls
    tar -xzf gunny_balls_jetson_release.tar.gz --strip-components=1 -C /opt/gunny_balls/
    sudo chown -R $USER:$USER /opt/gunny_balls
    ```

### B. User Permissions
The service runs under a non-root standard user (`vedant` in Profile A, `$USER` in Profile B). Ensure the user belongs to the `video` group:
```bash
sudo usermod -a -G video $USER
```

### C. Single Vision Launcher Rule (Prevent Dual Camera Contention)
> **CRITICAL:** The HIKROBOT GigE camera (`192.168.10.10`) permits only a single client connection.  
> You must run **EITHER** the systemd service (`main.service`) **OR** the desktop autostart entry (`gunny-balls-vision.desktop`), **NEVER BOTH**.  
> If enabling `main.service`, ensure the desktop entry is NOT in autostart:
> ```bash
> rm -f ~/.config/autostart/gunny-balls-vision.desktop
> ```

### D. GigE Camera Network & Socket Optimization
HIKROBOT MV-CS050-10GC GigE Vision cameras stream ~115 MB/s at 2448x2048 @ 23.1 FPS. To prevent kernel UDP packet drops:

1. **Increase socket receive buffer to 16 MB:**
```bash
sudo tee /etc/sysctl.d/62-hik-gigecam.conf << 'EOF'
net.core.rmem_max=16777216
net.core.rmem_default=16777216
EOF
sudo sysctl --system
```

2. **Configure GigE Network Interface (e.g. eth0):**
Set the Jetson Ethernet port to static IP `192.168.10.20` (netmask `255.255.255.0`) and enable Jumbo Frames (MTU 9000):
```bash
sudo ip addr add 192.168.10.20/24 dev eth0
sudo ip link set dev eth0 mtu 9000
sudo ip link set dev eth0 up
```

---

## 2. Interactive Pre-Flight Test

Before enabling the systemd service, verify camera and model execution interactively from terminal:

```bash
# Navigate to your deployment directory (Profile A or Profile B):
cd /home/vedant/JETSON_TRANSFER  # or cd /opt/gunny_balls

# Run headless pre-flight test with canonical 35000 us exposure:
python3 main.py --camera-ip 192.168.10.10 --exposure-us 35000 --gain-db 3.0 --conf 0.10 --iou 0.68 --imgsz 512 --no-display
```

Expected output:
- Canonical model loads: `./final_model.pt` (18.33 MB)
- Warmup completes on GPU
- Camera connects at `192.168.10.10` with Exposure=35000 us
- Continuous detection loop runs cleanly

---

## 3. Systemd Service Installation & Control

All commands below are executed on the **NVIDIA Jetson** terminal.

### Step 1: Install Service File
```bash
# For Profile A (/home/vedant/JETSON_TRANSFER):
sudo cp /home/vedant/JETSON_TRANSFER/main.service /etc/systemd/system/main.service

# For Profile B (/opt/gunny_balls):
sudo cp /opt/gunny_balls/main.service /etc/systemd/system/main.service
sudo sed -i "s|/home/vedant/JETSON_TRANSFER|/opt/gunny_balls|g" /etc/systemd/system/main.service
sudo sed -i "s|User=vedant|User=$USER|g" /etc/systemd/system/main.service
sudo sed -i "s|Group=vedant|Group=$USER|g" /etc/systemd/system/main.service
sudo sed -i "s|/home/vedant/yolo-env/bin/python|/usr/bin/python3|g" /etc/systemd/system/main.service
```

### Step 2: Reload systemd Daemon
```bash
sudo systemctl daemon-reload
```

### Step 3: Enable at Boot
```bash
sudo systemctl enable main.service
```

### Step 4: Start Service Now
```bash
sudo systemctl start main.service
```

### Step 5: Check Service Status
```bash
sudo systemctl status main.service
```

### Step 6: View Live Logs (journald)
```bash
journalctl -u main.service -f
```

### Step 7: Stop Service
```bash
sudo systemctl stop main.service
```

### Step 8: Disable Service at Boot (Rollback / Maintenance)
```bash
sudo systemctl disable main.service
```

### Step 9: Verify Process Clean Termination
If manually terminating or rolling back:
```bash
# Cleanly terminate any lingering main.py instance without affecting other python processes:
pgrep -f "main.py" | xargs -r kill -SIGINT
# Confirm port 9099 and camera release:
ss -tulpn | grep 9099
```


---

## 4. Headless vs HDMI GUI Display Mode

### Headless Mode (Pre-Configured Default in main.service)
In this release, `main.service` is pre-configured out-of-the-box for **Autonomous Headless Operation**:
- Configured with `--no-display` in `ExecStart` and `WantedBy=multi-user.target`.
- Zero display dependencies: operates completely independent of X11, Wayland, or desktop login sessions.
- Bypasses all `cv2.namedWindow()`, `cv2.imshow()`, and `cv2.waitKey()` calls.
- Encodes annotated inspection frames directly to shared memory (`/dev/shm/gunny_balls_frame.jpg`) for the web dashboard.
- Emits continuous heartbeat telemetry logs every 5 seconds to `journalctl -u main.service`:
  ```
  [HEARTBEAT] Pipeline: 23.1 FPS | Camera: 23.1 FPS | YOLO Detected: 5 | Kalman Coasting: 0 | Total: 5 | Quorum: YES
  ```
- The web dashboard (`gunny-dashboard.service`) provides the complete operator interface at `http://127.0.0.1:8000`.

### HDMI GUI Mode (Direct Monitor Display in Logged-In Desktop Session)
If an HDMI/DisplayPort monitor is attached to the Jetson and you want the OpenCV GUI window visible on screen:

**Recommended: Use Unified 1-Action Configuration Script**
```bash
cd /home/vedant/JETSON_TRANSFER
./gunny_system.sh enable-gui
```
This automatically:
1. Enables `gunny-dashboard.service` in systemd (starts at boot, binds `0.0.0.0:8000`).
2. Disables `main.service` (prevents dual-camera contention).
3. Installs `gunny-balls-vision.desktop` into `~/.config/autostart/` so the vision GUI starts inside the user's X11 desktop session upon auto-login.
4. Uses `scripts/start_vision_gui.sh` which sets `DISPLAY=:0`, selects CUDA Python, and launches `main.py` with telemetry and PLC trigger enabled.

*Note on Process Safety:* `main.py` includes built-in single-instance process locking (`/tmp/gunny_balls_vision.lock`). Even if an operator accidentally starts both services, duplicate camera contention is strictly prevented.

---

## 5. Boot Recovery Architecture

When the Jetson powers on:
```
JETSON POWER ON
      ↓
Linux boots
      ↓
network-online.target reached
      ↓
main.service launches main.py
      ↓
final_model.pt loads into GPU VRAM
      ↓
GigE camera negotiation (192.168.10.10)
      ↓
If camera is delayed: automatic retry every 2.0 seconds (systemd restarts on timeout)
      ↓
Live camera detection starts
      ↓
GREEN boxes = YOLO detections
CYAN boxes = Kalman coasting
      ↓
Continuous 24/7 autonomous operation
```
