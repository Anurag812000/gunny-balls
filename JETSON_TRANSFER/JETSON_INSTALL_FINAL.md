# Gunny Balls Vision — Final Jetson Desktop GUI Deployment Guide

> **NOTE ON DEPLOYMENT MODES:**  
> For the standard **autonomous headless cabinet deployment** using production systemd services (`main.service` and `gunny-dashboard.service`), refer to [`SERVICE_SETUP.md`](./SERVICE_SETUP.md).  
> This guide specifically documents the optional standalone **Desktop Session Autostart** mode (`gunny-balls-vision.desktop`) when an HDMI monitor is physically connected to the Jetson.

---

## 1. Physical Connectivity & Initial Checks

### A. Monitor Connection
1. Power off the Jetson.
2. Connect the monitor to the NVIDIA Jetson using your HDMI-to-DisplayPort cable/adapter. Note that some adapters are directional. Ensure it is specifically a "DisplayPort on monitor, HDMI on host" adapter if your monitor uses DP.
3. Power on the monitor, then power on the Jetson.
4. Verify that you see the normal Linux desktop environment appear.

### B. Camera Network Verification
Check that the Jetson Ethernet port is configured for the GigE camera:
```bash
ping -c 3 192.168.10.10
```
If this fails, ensure the Jetson network interface is statically set to `192.168.10.20`.

### C. Verify Jetson Username
Check your current username, as we will need it to configure autostart:
```bash
whoami
```
*(Commonly `jetson` or the user created during JetPack setup)*

---

## 2. Install the Production Package

### A. Canonical Production Layout (Profile A — Recommended)
Extract the release archive directly into `/home/vedant/`:
```bash
# 1. Extract archive to /home/vedant/JETSON_TRANSFER
tar -xzf gunny_balls_jetson_release.tar.gz -C /home/vedant/

# 2. Create canonical compatibility symlink so /opt/gunny_balls resolves directly to the project:
sudo ln -sfn /home/vedant/JETSON_TRANSFER /opt/gunny_balls
```
This single symlink ensures both systemd services (`main.service`, `gunny-dashboard.service`) and desktop launchers (`gunny-balls-vision.desktop`) operate out of the box without modifying any service configuration.

### B. Standalone /opt/gunny_balls Layout (Profile B)
If your Jetson strictly uses `/opt/gunny_balls` without a `/home/vedant` user:
```bash
sudo mkdir -p /opt/gunny_balls
tar -xzf gunny_balls_jetson_release.tar.gz --strip-components=1 -C /opt/gunny_balls/
sudo chown -R $USER:$USER /opt/gunny_balls
```

Ensure dependencies (Ultralytics, OpenCV, PyTorch) are already present in your Jetson Python environment. **Do not reinstall dependencies.**

---

## 3. Pre-Flight Test (Interactive)

Before setting up autostart, verify that the graphical OpenCV window opens correctly on your monitor.

From the Jetson desktop (open a terminal inside the desktop GUI):
```bash
cd /home/vedant/JETSON_TRANSFER  # or cd /opt/gunny_balls
/home/vedant/yolo-env/bin/python main.py --camera-ip 192.168.10.10
# Or using system python:
# python3 main.py --camera-ip 192.168.10.10
```
- The application should initialize and connect to the camera.
- An OpenCV window should pop up displaying the live feed, HUD, and green/cyan bounding boxes.
- Close the window or press `Ctrl+C` in the terminal to exit.

---

## 4. Install the Autostart Configuration

We use the standard Linux desktop `autostart` system to ensure the application launches with full access to the X11/Wayland display as soon as the user logs in.

> **CRITICAL: SINGLE VISION LAUNCHER RULE (PREVENT DUAL CAMERA CONTENTION)**  
> The HIKROBOT GigE camera (`192.168.10.10`) permits only a single client connection.  
> You must run **EITHER** desktop autostart (`gunny-balls-vision.desktop`) **OR** the background systemd service (`main.service`), **NEVER BOTH**.  
> If enabling desktop autostart, disable `main.service` immediately so they do not fight for the camera:
> ```bash
> sudo systemctl disable --now main.service
> ```

### Step 1: Automated 1-Action Configuration (Recommended)
You can configure both the desktop autostart and the dashboard service in a single command using the unified management script:
```bash
cd /home/vedant/JETSON_TRANSFER
./gunny_system.sh enable-gui
```
This automatically enables `gunny-dashboard.service`, stops and disables `main.service` to prevent camera contention, and installs `gunny-balls-vision.desktop` into `~/.config/autostart/`.

### Step 2: Manual Installation (Alternative)
```bash
mkdir -p ~/.config/autostart
cp /home/vedant/JETSON_TRANSFER/gunny-balls-vision.desktop ~/.config/autostart/
chmod +x ~/.config/autostart/gunny-balls-vision.desktop
chmod +x /home/vedant/JETSON_TRANSFER/scripts/start_vision_gui.sh
```
*Note: `gunny-balls-vision.desktop` invokes `scripts/start_vision_gui.sh`, which automatically configures `DISPLAY=:0`, selects `/home/vedant/yolo-env/bin/python`, sets up CUDA and MVS library paths, stops any conflicting background service, and starts `main.py` with the verified production parameters and telemetry publisher.*

This configuration launches the detector gracefully as a GUI application. It is set to retry connecting to the camera infinitely (`--max-reconnect-attempts 0`) to survive slow network initialization at boot.

---

## 5. Enable and Test Startup

1. Reboot the Jetson to simulate a cold start:
   ```bash
   sudo reboot
   ```
2. Wait for the Jetson to boot and auto-login to the desktop.
3. The Gunny Balls Vision window should automatically appear after the desktop loads and camera connects.

---

## 6. Operation & Maintenance

### Stopping and Restarting the Detector
- To **stop** the detector, simply click the close button (X) on the OpenCV window, or press `q` or `Esc` while the window is focused.
- To **stop cleanly from terminal**, use targeted process signaling (do NOT use broad `pkill`):
  ```bash
  pgrep -f "main.py" | xargs -r kill -SIGINT
  ```
- To **restart** the detector manually without rebooting, double-click the `gunny-balls-vision.desktop` file (if you copied it to your Desktop), or run from terminal:
  ```bash
  python3 main.py --max-reconnect-attempts 0
  ```

### Checking Application Logs
If the detector is started via desktop autostart, its logs will typically be captured by the desktop session's journal. You can view them with:
```bash
journalctl --user -xe | grep "GunnyBall"
```
Or, simply run the application manually in a terminal as shown in Step 3 to see the live console logs.


---

## 7. Troubleshooting

### Black Screen / No Monitor Signal
- HDMI-to-DP cables are often **unidirectional** (e.g., DP output from PC to HDMI monitor input). If you are trying to output HDMI from the Jetson into a DP port on a monitor, you need an active HDMI-to-DP converter, not a passive DP-to-HDMI cable.
- Try a standard HDMI-to-HDMI cable and monitor to confirm Jetson video output works.

### Missing OpenCV Window (Application Doesn't Start on Boot)
- Ensure your Jetson is configured for **Auto-Login**. If it is stuck at the login screen, the `autostart` sequence will not trigger.
- Run `journalctl --user -xe` and look for Python exceptions.

### Repeated Startup Failures or Camera Connection Failures
- The app is designed to wait and retry infinitely (`--max-reconnect-attempts 0`) for the camera.
- If it never connects, physically check the Ethernet cable between the Jetson and camera.
- Ping the camera `ping 192.168.10.10` from a terminal to confirm low-level networking is active.

### Switching to Headless Mode (No Monitor Attached)
If you need to deploy the Jetson without the HDMI monitor in the future:
1. Remove the autostart file: `rm ~/.config/autostart/gunny-balls-vision.desktop`
2. Enable the background systemd service which runs securely without a desktop:
   ```bash
   sudo systemctl enable --now main.service
   ```
