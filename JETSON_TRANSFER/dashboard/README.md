# Gunny Balls Jetson Inspection Dashboard — Deployment Guide

This guide details the deployment packaging, runtime configuration, and operating instructions for the **Gunny Balls Inspection Dashboard** on the **NVIDIA Jetson Orin Nano**.

---

## 1. System Architecture & Safety Boundaries

The dashboard interface is designed with a strict **air-gap separation** from the real-time vision inspection pipeline:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        NVIDIA JETSON ORIN NANO                         │
│                                                                        │
│  [ Real-Time Vision Pipeline ]              [ Dashboard Subsystem ]    │
│  • HikCameraStream (GigE 192.168.10.10)     • FastAPI Backend Server   │
│  • YOLOv11s TensorRT/GPU Inference          • Localhost: 127.0.0.1:8000│
│  • ByteTrack Tracker + Debounce             • Dedicated Python venv    │
│  • Siemens S7-1200 Modbus (192.168.10.2)    • Isolated from Vision Run │
│  • Managed by: main.service                 • Proposed: dashboard svc  │
│                                                        │               │
│                                                [ React Frontend ]      │
│                                                • Static Single-Page App│
│                                                • Neon/Black Industrial │
│                                                • WebSockets @ 10 Hz    │
└────────────────────────────────────────────────────────────────────────┘
```

### Core Safety Rules
1. **Process Separation:** The dashboard backend runs in its own dedicated Python virtual environment, completely isolated from CUDA/PyTorch dependencies of the vision pipeline.
2. **No Hardware Access:** The dashboard never communicates directly with the HIKROBOT GigE camera or the Siemens S7-1200 PLC.
3. **Localhost Binding:** All services bind strictly to `127.0.0.1`. No ports are exposed to external factory subnets.
4. **Zero Hardware Mutation:** Settings sliders remain simulation-only. Backend mutation (`PATCH /api/settings`) returns `403 Forbidden`.
5. **No Databases or Message Brokers:** Operates entirely in-memory with zero broker overhead.

---

## 2. Target Environment Specifications

- **Target Platform:** NVIDIA Jetson Orin Nano Developer Kit (8GB)
- **Target OS:** Ubuntu 20.04 LTS (JetPack 5.x) or Ubuntu 22.04 LTS (JetPack 6.x)
- **Target Architecture:** aarch64 (ARM64)
- **Filesystem Location:** `/home/vedant/JETSON_TRANSFER/dashboard` (Profile A default) or `/opt/gunny_balls/dashboard` (Profile B)
- **System User:** `vedant` (Profile A default) or `$USER` / `jetson` (Profile B)
- **Resource Budget:**
  - Backend: < 1.5% single CPU core, ~45 MB RAM
  - Frontend: Static client-side assets served to local Chromium/browser

---

## 3. Deployment Packaging Steps

### Step 1: Frontend Production Compilation
Compile the React/TypeScript frontend into static production assets:

```bash
# Navigate to dashboard/frontend (Profile A or Profile B):
cd /home/vedant/JETSON_TRANSFER/dashboard/frontend  # or cd /opt/gunny_balls/dashboard/frontend

# 1. Install frontend build dependencies (if building on Jetson)
npm ci --prefer-offline

# 2. Build production bundle (tsc -b && vite build)
npm run build
```

The resulting optimized static distribution is placed in `dist/`:
- `dist/index.html` (~1 kB)
- `dist/assets/index-*.css` (~23 kB)
- `dist/assets/index-*.js` (~278 kB)

### Step 2: Backend Dedicated Virtual Environment
Create a clean, isolated virtual environment to prevent package version conflicts with the Jetson system Python or JetPack libraries:

```bash
# Navigate to dashboard/backend (Profile A or Profile B):
cd /home/vedant/JETSON_TRANSFER/dashboard/backend  # or cd /opt/gunny_balls/dashboard/backend

# 1. Create virtualenv
python3 -m venv .venv

# 2. Activate virtualenv
source .venv/bin/activate

# 3. Upgrade pip tooling
pip install --upgrade pip setuptools wheel

# 4. Install minimal backend requirements
pip install -r requirements.txt
```

Verified dependencies in `requirements.txt`:
- `fastapi >= 0.110.0`
- `uvicorn[standard] >= 0.28.0`
- `pydantic >= 2.6.0`
- `websockets >= 12.0`

---

## 4. Manual Startup & Verification

### A. Start Backend (Interactive Mode)
```bash
cd /home/vedant/JETSON_TRANSFER/dashboard/backend  # or cd /opt/gunny_balls/dashboard/backend
./.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### B. Verify Endpoints
In a separate terminal on the Jetson:

```bash
# 1. Health check
curl -s http://127.0.0.1:8000/api/health | jq .

# 2. Inspection settings
curl -s http://127.0.0.1:8000/api/settings | jq .

# 3. Telemetry snapshot
curl -s http://127.0.0.1:8000/api/telemetry | jq .

# 4. Verify settings write protection (must return 403)
curl -s -X PATCH http://127.0.0.1:8000/api/settings \
     -H "Content-Type: application/json" \
     -d '{"exposure_us": 8000}' | jq .
```

### C. Serve & Open Frontend Locally
To view the dashboard on the Jetson local operator display:

```bash
# Serve static production dist locally on port 5173
cd /home/vedant/JETSON_TRANSFER/dashboard/frontend  # or cd /opt/gunny_balls/dashboard/frontend
npx vite preview --host 127.0.0.1 --port 5173
# Or using Python:
# python3 -m http.server 5173 --bind 127.0.0.1 --directory dist
```

Navigate to `http://127.0.0.1:5173` in the local browser.

---

## 5. Clean Shutdown Procedure

- **Interactive Mode:** Send `SIGINT` via `Ctrl+C`. Uvicorn and Vite cleanly terminate all WebSocket client connections and release port `8000` and `5173`.
- **Background Mode:**
  ```bash
  kill -SIGINT <PID>
  ```
- **Port Release Verification:**
  ```bash
  ss -tulpn | grep -E "8000|5173"
  ```

---

## 6. Systemd Service Integration (`gunny-dashboard.service`)

The systemd unit file is provided at [`dashboard/gunny-dashboard.service`](./gunny-dashboard.service).

### Installation Instructions:
```bash
# For Profile A (/home/vedant/JETSON_TRANSFER):
sudo cp /home/vedant/JETSON_TRANSFER/dashboard/gunny-dashboard.service /etc/systemd/system/gunny-dashboard.service

# For Profile B (/opt/gunny_balls):
sudo cp /opt/gunny_balls/dashboard/gunny-dashboard.service /etc/systemd/system/gunny-dashboard.service
sudo sed -i "s|/home/vedant/JETSON_TRANSFER|/opt/gunny_balls|g" /etc/systemd/system/gunny-dashboard.service
sudo sed -i "s|User=vedant|User=$USER|g" /etc/systemd/system/gunny-dashboard.service
sudo sed -i "s|Group=vedant|Group=$USER|g" /etc/systemd/system/gunny-dashboard.service

# 2. Reload systemd daemon
sudo systemctl daemon-reload

# 3. Enable service at boot
sudo systemctl enable gunny-dashboard.service

# 4. Start service immediately
sudo systemctl start gunny-dashboard.service

# 5. Check status
sudo systemctl status gunny-dashboard.service

# 6. View live journald logs
journalctl -u gunny-dashboard.service -f

# 7. Stop and disable (Rollback / Maintenance)
sudo systemctl stop gunny-dashboard.service
sudo systemctl disable gunny-dashboard.service
```


---

## 7. Troubleshooting & Log Inspection

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| `BACKEND: DISCONNECTED` on UI | Backend process not running or port 8000 closed | Check `journalctl -u gunny-dashboard.service` or start Uvicorn |
| `BACKEND: STALE (>2.5s)` on UI | WebSocket stream stopped publishing frames | Verify backend event loop health; restart service |
| `HTTP 403 Forbidden` on PATCH | Parameter mutation safety guard active | Expected behavior. Settings mutation is locked by design |
| Port `8000` already in use | Lingering process from prior test run | Find PID with `lsof -i :8000` and terminate cleanly |
