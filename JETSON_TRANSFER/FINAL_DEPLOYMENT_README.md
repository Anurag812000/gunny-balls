# Gunny Balls Vision & PLC Inspection System — Final Deployment Guide

**Target Platform:** NVIDIA Jetson Orin Nano (JetPack 5.x / 6.x, Linux aarch64)  
**Target User:** `vedant` (Profile A) / `$USER` (Profile B)  
**Canonical Directory:** `/home/vedant/JETSON_TRANSFER` (symlinked to `/opt/gunny_balls`)  
**Deployment Package:** `JETSON_FINAL_TRANSFER`

---

## 1. System Architecture & Components

The Gunny Balls inspection system coordinates high-speed vision inspection, PLC automation, and remote telemetry monitoring across four integrated components:

```
+---------------------------------------------------------------------------------------------+
|                                    NVIDIA JETSON ORIN NANO                                  |
|                                                                                             |
|   +--------------------------+                         +--------------------------------+   |
|   | gunny-dashboard.service  |                         |   Gunny Balls Vision Process   |   |
|   | (systemd background svc) |                         | (Desktop GUI / main.service)   |   |
|   |                          |  UDP 9099 (Telemetry)  |                                |   |
|   | uvicorn app.main:app     |<------------------------| main.py                        |   |
|   | 0.0.0.0:8000             |                         |  - YOLOv11s Tracking (imgsz 512)|  |
|   | - React SPA Static UI    |  UDP 9098 (Live Mutate) |  - HIKROBOT Driver (GigE MVS)  |   |
|   | - REST & WS API          |------------------------>|  - Siemens S7-1200 Modbus      |   |
|   +--------------------------+                         |  - OpenCV Monitor Window       |   |
|               ^                                        +--------------------------------+   |
|               |                                                  |              |           |
+---------------|--------------------------------------------------|--------------|-----------+
                |                                                  |              |
                v                                                  v              v
     Web Browser Clients                                   Physical HDMI     Siemens S7-1200
  http://192.168.10.20:8000                                   Monitor             PLC
  (Live feed, telemetry & controls)                        (Annotated Feed) 192.168.10.2:502
```

1. **Vision Inspection Engine (`main.py` / `live_camera_app_optimized.py`):**
   - **Camera:** HIKROBOT MV-CS050-10GC GigE Vision @ `192.168.10.10` (Exposure: 35000 us, Gain: 3.0 dB).
   - **Inference:** `final_model.pt` (YOLOv11s, imgsz=512, conf=0.10, iou=0.68) on CUDA GPU.
   - **Tracking:** ByteTrack with 3-frame Kalman coasting (Green = YOLO matched, Cyan = Kalman coasting).
   - **Physical Display:** Real-time OpenCV HUD window on the attached HDMI/DisplayPort monitor.
   - **Process Lock:** Single-instance protection via `/tmp/gunny_balls_vision.lock` to prevent dual camera contention.
2. **Dashboard Backend (`gunny-dashboard.service`):**
   - Independent systemd service running FastAPI/Uvicorn on port `8000` (`0.0.0.0:8000`).
   - Serves prebuilt React/TypeScript dashboard to `http://192.168.10.20:8000` (and `http://127.0.0.1:8000`).
   - Ingests UDP datagrams on port `9099`, broadcasts telemetry over WebSocket `/ws/telemetry`.
   - Streams live annotated MJPEG frames from shared memory (`/dev/shm/gunny_balls_frame.jpg`).
3. **Live Settings Mutation (Zero Reconnects):**
   - Operator changes numeric inputs (exposure, gain, conf, iou, ball diameter, quorum) in web UI.
   - Dashboard client sends REST `POST /api/settings` -> backend dispatches UDP packet to `127.0.0.1:9098`.
   - Vision process's `RuntimeSettingsServer` applies updates directly to camera/model/PLC live without reopening the camera connection.
4. **Siemens S7-1200 PLC Integration (`plc_trigger.py` / `plc_modbus_client.py`):**
   - Modbus TCP connection to PLC at `192.168.10.2:502`, Unit ID `1`.
   - Triggers when 5 balls strictly greater than 40 mm are detected and tracked.
   - Holding Register: `0`, Trigger Value: `1` (ON) / `0` (OFF).
   - **Commissioning Safety:** Real writes are disabled by default (`--plc-enable-writes` omitted) for initial installation safety.

---

## 2. Installation on NVIDIA Jetson

### Step 1: Extract Release Package
```bash
# Extract into /home/vedant/
cd /home/vedant
tar -xzf JETSON_FINAL_TRANSFER.tar.gz

# Create canonical compatibility symlink so /opt/gunny_balls resolves directly:
sudo ln -sfn /home/vedant/JETSON_FINAL_TRANSFER /opt/gunny_balls
```

### Step 2: Configure GigE Network Interface
Configure the Jetson Ethernet port statically for the camera and PLC subnet:
```bash
sudo ip addr add 192.168.10.20/24 dev eth0 2>/dev/null || true
sudo ip link set dev eth0 mtu 9000
sudo ip link set dev eth0 up
```

### Step 3: Optimize Kernel Network Buffer
```bash
sudo tee /etc/sysctl.d/62-hik-gigecam.conf << 'EOF'
net.core.rmem_max=16777216
net.core.rmem_default=16777216
EOF
sudo sysctl --system
```

---

## 3. One-Action Startup Configuration

Choose the startup configuration matching your physical hardware deployment:

### Option A: Physical HDMI Monitor Deployment (Recommended)
Configures the system so powering on or rebooting the Jetson automatically brings up:
- The dashboard at `http://192.168.10.20:8000`
- The live detection feed window on the physical HDMI monitor
- HIKROBOT camera, YOLO tracking, and PLC trigger monitoring

Run the one-step configuration:
```bash
cd /home/vedant/JETSON_FINAL_TRANSFER
./gunny_system.sh enable-gui
```
*What this does:*
1. Installs and enables `gunny-dashboard.service` in systemd (starts at boot).
2. Installs `gunny-balls-vision.desktop` into `~/.config/autostart/` (starts inside logged-in desktop session).
3. Disables `main.service` so background and desktop instances never compete for the camera.

### Option B: Headless Cabinet Deployment (No Physical Monitor)
If operating inside a closed industrial enclosure without an attached monitor:
```bash
cd /home/vedant/JETSON_FINAL_TRANSFER
./gunny_system.sh enable-headless
```
*What this does:*
1. Enables both `gunny-dashboard.service` and `main.service` in systemd.
2. Removes desktop autostart.
3. Access all video and telemetry via `http://192.168.10.20:8000`.

---

## 4. System Management Workflow

The unified `./gunny_system.sh` script provides simple management commands:

| Action | Command | Description |
|---|---|---|
| **Start (GUI)** | `./gunny_system.sh start` | Starts dashboard service and opens GUI window on physical monitor |
| **Start (Headless)** | `./gunny_system.sh start-headless` | Starts dashboard and headless vision background service |
| **Stop** | `./gunny_system.sh stop` | Cleanly stops all vision and dashboard services and processes |
| **Status** | `./gunny_system.sh status` | Checks service states, active processes, ports (8000, 9099, 9098), camera ping, PLC ping |
| **Restart** | `./gunny_system.sh restart` | Cleanly restarts both dashboard and vision systems |
| **Logs** | `./gunny_system.sh logs` | Follows live journald logs for dashboard and vision pipeline |

---

## 5. Desktop Session Requirements

When displaying video on the physical monitor:
1. **Desktop Auto-Login:** The Jetson must be configured to auto-login to the desktop user account (`vedant`). If the system stops at the login prompt, graphical autostart will not execute until an operator logs in.
2. **Display cables:** Ensure using an active HDMI-to-DisplayPort adapter if connecting an HDMI Jetson port to a DP monitor (standard passive cables are unidirectional DP->HDMI only).
3. **Display resilience:** The vision pipeline includes automatic try/except guards around X11 window initialization. If the display server is delayed or temporarily drops, the application falls back to headless mode without terminating camera acquisition or PLC tracking.

---

## 6. Verified PLC Configuration & Commissioning Safety

| Parameter | Verified Setting | Description |
|---|---|---|
| **PLC Model** | Siemens S7-1200 | Industrial PLC |
| **Host IP** | `192.168.10.2` | Dedicated PLC Modbus TCP IP |
| **Port** | `502` | Standard Modbus TCP port |
| **Modbus Unit ID** | `1` | Slave/Unit address |
| **Holding Register** | `0` | Trigger state register |
| **Active Value** | `1` | High level write when 5 balls > 40 mm detected |
| **Idle Value** | `0` | Low level write when quorum is not met |
| **Commissioning State**| **WRITES DISABLED** | Real network writes disabled for initial installation safety |

### Enabling Physical PLC Writes After Mechanical Commissioning
Once the camera optical alignment, YOLO tracking accuracy, and network link to `192.168.10.2:502` have been verified on site:
1. **Interactive test:** Pass `--plc-enable-writes` to `main.py` or edit `scripts/start_vision_gui.sh`.
2. **Configuration file:** Set `"enable_real_writes": true` in `gunny_balls_jetson_deployment/config/system_config.json`.
3. **Service:** Add `--plc-enable-writes` to `main.service` if running in headless mode.

---

## 7. Remaining Hardware Verification Checklist

The following tests require physical connection to the Jetson Orin Nano hardware:

- [ ] **Physical Camera Verification:** Connect HIKROBOT camera to Ethernet port. Verify `ping 192.168.10.10` returns `< 1 ms`. Confirm exposure readback matches 35000 us.
- [ ] **Physical Monitor Verification:** Attach HDMI cable and monitor. Power cycle Jetson. Verify auto-login occurs and OpenCV window displays live video feed with GREEN (detected) and CYAN (tracked) bounding boxes.
- [ ] **Dashboard Network Verification:** Open web browser on operator workstation at `http://192.168.10.20:8000`. Confirm live MJPEG video stream, telemetry graphs, and status badge indicates `LIVE`.
- [ ] **Live Settings Verification:** Update exposure to 30000 us in the web dashboard and click `Apply Settings`. Verify camera exposure updates immediately without dropping the video feed.
- [ ] **Siemens S7-1200 PLC Verification:** Ping `192.168.10.2`. Inspect Modbus register `0` on the S7-1200 PLC ladder logic to verify state transitions upon presenting 5 balls.
