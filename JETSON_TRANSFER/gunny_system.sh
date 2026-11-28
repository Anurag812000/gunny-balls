#!/bin/bash
# =============================================================================
# Gunny Balls Inspection System — Unified Control & Status Script
# =============================================================================
# Single-entrypoint management script for the Gunny Balls Vision & PLC system.
#
# Exactly ONE vision startup path is active at a time:
#   GUI mode      : desktop autostart (~/.config/autostart/gunny-balls-vision.desktop)
#                   runs scripts/start_vision_gui.sh -> main.py with the monitor window.
#                   main.service is disabled and cannot start (ConditionPathExists).
#   Headless mode : main.service (systemd) runs main.py --no-display; no autostart entry.
# The dashboard backend (gunny-dashboard.service) runs at boot in both modes.
#
# Commands (run as the Jetson user 'vedant', not with sudo; sudo is asked for where needed):
#   ./gunny_system.sh start            # Start dashboard backend and live GUI vision pipeline
#   ./gunny_system.sh start-headless   # Start dashboard backend and headless vision service
#   ./gunny_system.sh stop             # Cleanly stop all vision and dashboard services/processes
#   ./gunny_system.sh status           # Comprehensive status report (services, ports, hardware)
#   ./gunny_system.sh restart          # Clean restart of vision pipeline and dashboard
#   ./gunny_system.sh enable-gui       # Boot configuration for the physical monitor (desktop autostart)
#   ./gunny_system.sh enable-headless  # Boot configuration for the headless cabinet (systemd)
#   ./gunny_system.sh enable-autologin # Log the desktop in automatically at boot (GDM3; GUI mode)
#   ./gunny_system.sh logs             # Follow journald logs for dashboard and vision (both modes)
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

CAMERA_IP="192.168.10.10"
PLC_IP="192.168.10.2"
JETSON_IP="192.168.10.20"
DASHBOARD_PORT=8000
TELEMETRY_PORT=9099
SETTINGS_PORT=9098

# User / paths the unit files are written for (main.service, gunny-dashboard.service)
TARGET_USER="vedant"
AUTOSTART_FILE="${HOME}/.config/autostart/gunny-balls-vision.desktop"
VISION_LOCK="/tmp/gunny_balls_vision.lock"
GDM_CONF="/etc/gdm3/custom.conf"
SYSTEM_CONFIG="${SCRIPT_DIR}/gunny_balls_jetson_deployment/config/system_config.json"

print_header() {
    echo -e "${BLUE}===================================================================${NC}"
    echo -e "${BLUE}  GUNNY BALLS REAL-TIME INSPECTION SYSTEM — JETSON ORIN NANO       ${NC}"
    echo -e "${BLUE}===================================================================${NC}"
}

die() {
    echo -e "${RED}ERROR: $*${NC}" >&2
    exit 1
}

require_target_user() {
    # The autostart entry lives in the user's HOME and the units run as TARGET_USER
    if [ "$(id -u)" -eq 0 ]; then
        die "Run this command as '${TARGET_USER}' without sudo (it asks for sudo itself where needed)."
    fi
    if [ "$(id -un)" != "${TARGET_USER}" ]; then
        echo -e "${YELLOW}WARNING: running as '$(id -un)', but main.service / gunny-dashboard.service run as '${TARGET_USER}' with paths under /home/${TARGET_USER}.${NC}"
    fi
}

install_units() {
    # Install the project's unit files (failures are reported, never silently ignored)
    echo -e "  Installing systemd unit files into /etc/systemd/system ..."
    sudo install -m 644 "${SCRIPT_DIR}/dashboard/gunny-dashboard.service" /etc/systemd/system/gunny-dashboard.service \
        || die "Could not install gunny-dashboard.service (sudo required)."
    sudo install -m 644 "${SCRIPT_DIR}/main.service" /etc/systemd/system/main.service \
        || die "Could not install main.service (sudo required)."
    sudo systemctl daemon-reload || die "systemctl daemon-reload failed."
}

vision_lock_held() {
    # True while a main.py process holds the single-instance lock
    command -v flock >/dev/null 2>&1 || return 1
    [ -e "${VISION_LOCK}" ] || return 1
    flock -n "${VISION_LOCK}" true 2>/dev/null && return 1
    return 0
}

wait_for_vision_exit() {
    # Wait (max ~20 s) until no vision process holds the lock any more
    local i
    for i in $(seq 1 40); do
        vision_lock_held || return 0
        sleep 0.5
    done
    return 1
}

autologin_status() {
    # Prints ENABLED / DISABLED / UNKNOWN (+ display manager) for TARGET_USER
    if [ -f "${GDM_CONF}" ]; then
        if grep -Eq '^[[:space:]]*AutomaticLoginEnable[[:space:]]*=[[:space:]]*([Tt]rue|1)[[:space:]]*$' "${GDM_CONF}" \
           && grep -Eq "^[[:space:]]*AutomaticLogin[[:space:]]*=[[:space:]]*${TARGET_USER}[[:space:]]*$" "${GDM_CONF}"; then
            echo "ENABLED (gdm3, user ${TARGET_USER})"
        else
            echo "DISABLED (gdm3: ${GDM_CONF})"
        fi
    elif ls /etc/lightdm/lightdm.conf /etc/lightdm/lightdm.conf.d/*.conf >/dev/null 2>&1; then
        if grep -Ehq "^[[:space:]]*autologin-user[[:space:]]*=[[:space:]]*${TARGET_USER}[[:space:]]*$" \
            /etc/lightdm/lightdm.conf /etc/lightdm/lightdm.conf.d/*.conf 2>/dev/null; then
            echo "ENABLED (lightdm, user ${TARGET_USER})"
        else
            echo "DISABLED (lightdm)"
        fi
    else
        echo "UNKNOWN (no gdm3 / lightdm configuration found)"
    fi
}

cmd_start() {
    print_header
    echo -e "${YELLOW}[Action] Starting Gunny Balls System (GUI Mode)...${NC}"

    # 1. Start dashboard backend service
    if command -v systemctl >/dev/null 2>&1; then
        echo -e "  Starting dashboard service (gunny-dashboard.service)..."
        sudo systemctl start gunny-dashboard.service \
            || echo -e "${YELLOW}  WARNING: gunny-dashboard.service could not be started (dashboard unavailable).${NC}"
    fi

    # 2. Launch GUI vision pipeline
    echo -e "  Launching live vision pipeline with physical monitor display..."
    # Invoke through bash so a missing executable bit (e.g. after copying from Windows) does not matter
    if [ -f "${SCRIPT_DIR}/scripts/start_vision_gui.sh" ]; then
        exec /bin/bash "${SCRIPT_DIR}/scripts/start_vision_gui.sh" "$@"
    else
        echo -e "${RED}ERROR: scripts/start_vision_gui.sh not found!${NC}" >&2
        exit 1
    fi
}

cmd_start_headless() {
    print_header
    echo -e "${YELLOW}[Action] Starting Gunny Balls System (Headless Cabinet Mode)...${NC}"
    command -v systemctl >/dev/null 2>&1 || die "systemctl not available on this system."
    if [ -f "${AUTOSTART_FILE}" ]; then
        # main.service has ConditionPathExists=!<autostart file> and would be skipped silently
        die "GUI mode is configured (${AUTOSTART_FILE} exists), so main.service will not start. Switch modes with: bash ${SCRIPT_DIR}/gunny_system.sh enable-headless"
    fi
    echo -e "  Starting gunny-dashboard.service..."
    sudo systemctl start gunny-dashboard.service || die "gunny-dashboard.service failed to start (journalctl -u gunny-dashboard.service)."
    echo -e "  Starting main.service..."
    sudo systemctl start main.service || die "main.service failed to start (journalctl -u main.service)."
    sleep 2
    if systemctl is-active --quiet main.service; then
        echo -e "${GREEN}Services started.${NC} (The camera is connected at application level; see: journalctl -u main.service -f)"
    else
        echo -e "${YELLOW}main.service is not active (another vision instance may hold the camera). See: journalctl -u main.service -n 50${NC}"
    fi
    echo -e "Dashboard accessible at: http://${JETSON_IP}:${DASHBOARD_PORT}"
}

cmd_stop() {
    print_header
    echo -e "${YELLOW}[Action] Stopping all Gunny Balls services and processes...${NC}"

    # Stop systemd services if present
    if command -v systemctl >/dev/null 2>&1; then
        echo -e "  Stopping main.service..."
        sudo systemctl stop main.service 2>/dev/null || true
        echo -e "  Stopping gunny-dashboard.service..."
        sudo systemctl stop gunny-dashboard.service 2>/dev/null || true
    fi

    # Stop the GUI launcher retry loop first so it does not relaunch the vision process.
    # SIGTERM (not SIGINT): background shells ignore SIGINT, so it may never reach the launcher's trap.
    echo -e "  Stopping GUI vision launcher (start_vision_gui.sh) if running..."
    pkill -TERM -f "scripts/start_vision_gui.sh" 2>/dev/null || true

    # Send SIGINT to any running main.py processes for clean camera & PLC shutdown
    echo -e "  Terminating any active vision processes cleanly (SIGINT)..."
    pgrep -f "main.py" | xargs -r kill -SIGINT 2>/dev/null || true
    sleep 1

    # If still alive, terminate cleanly
    pgrep -f "main.py" | xargs -r kill -SIGTERM 2>/dev/null || true

    echo -e "${GREEN}All Gunny Balls processes stopped.${NC}"
}

cmd_status() {
    print_header
    echo -e "${BLUE}--- STARTUP MODE ---${NC}"
    local main_enabled="disabled"
    if command -v systemctl >/dev/null 2>&1; then
        main_enabled=$(systemctl is-enabled main.service 2>/dev/null || echo "disabled")
    fi
    if [ -f "${AUTOSTART_FILE}" ] && [ "${main_enabled}" = "enabled" ]; then
        echo -e "  Mode: ${YELLOW}GUI autostart AND main.service enabled${NC} (main.service is blocked by its condition; run enable-gui or enable-headless to clean up)"
    elif [ -f "${AUTOSTART_FILE}" ]; then
        echo -e "  Mode: ${GREEN}GUI (physical monitor)${NC} — desktop autostart: ${AUTOSTART_FILE}"
    elif [ "${main_enabled}" = "enabled" ]; then
        echo -e "  Mode: ${GREEN}HEADLESS${NC} — main.service enabled at boot"
    else
        echo -e "  Mode: ${YELLOW}NONE${NC} — vision does not start at boot (run enable-gui or enable-headless)"
    fi
    echo -e "  Desktop auto-login: $(autologin_status)"

    echo -e "\n${BLUE}--- SYSTEM SERVICES STATUS ---${NC}"
    if command -v systemctl >/dev/null 2>&1; then
        DASH_STATUS=$(systemctl is-active gunny-dashboard.service 2>/dev/null || echo "inactive")
        MAIN_STATUS=$(systemctl is-active main.service 2>/dev/null || echo "inactive")
        DASH_ENABLED=$(systemctl is-enabled gunny-dashboard.service 2>/dev/null || echo "disabled")
        echo -e "  gunny-dashboard.service : $([ "$DASH_STATUS" = "active" ] && echo -e "${GREEN}ACTIVE${NC}" || echo -e "${YELLOW}$DASH_STATUS${NC}") (boot: ${DASH_ENABLED})"
        echo -e "  main.service (headless) : $([ "$MAIN_STATUS" = "active" ] && echo -e "${GREEN}ACTIVE${NC}" || echo -e "${YELLOW}$MAIN_STATUS${NC}") (boot: ${main_enabled})"
    else
        echo -e "  systemctl: not available"
    fi

    echo -e "\n${BLUE}--- ACTIVE PROCESSES ---${NC}"
    MAIN_PIDS=$(pgrep -f "main.py" || true)
    UVICORN_PIDS=$(pgrep -f "uvicorn app.main:app" || true)
    GUI_PIDS=$(pgrep -f "scripts/start_vision_gui.sh" || true)
    if [ -n "$MAIN_PIDS" ]; then
        echo -e "  Vision Process (main.py): ${GREEN}RUNNING${NC} (PID: $MAIN_PIDS)"
    else
        echo -e "  Vision Process (main.py): ${YELLOW}NOT RUNNING${NC}"
    fi
    if [ -n "$GUI_PIDS" ]; then
        echo -e "  GUI Launcher            : ${GREEN}RUNNING${NC} (PID: $GUI_PIDS)"
    fi
    if vision_lock_held; then
        echo -e "  Vision instance lock    : HELD (${VISION_LOCK})"
    else
        echo -e "  Vision instance lock    : free"
    fi
    if [ -n "$UVICORN_PIDS" ]; then
        echo -e "  Dashboard Backend       : ${GREEN}RUNNING${NC} (PID: $UVICORN_PIDS)"
    else
        echo -e "  Dashboard Backend       : ${YELLOW}NOT RUNNING${NC}"
    fi

    echo -e "\n${BLUE}--- NETWORK PORTS ---${NC}"
    if command -v ss >/dev/null 2>&1; then
        ss -tulpn | grep -E "(${DASHBOARD_PORT}|${TELEMETRY_PORT}|${SETTINGS_PORT})" || echo -e "  No listening ports detected."
    elif command -v netstat >/dev/null 2>&1; then
        netstat -tulpn 2>/dev/null | grep -E "(${DASHBOARD_PORT}|${TELEMETRY_PORT}|${SETTINGS_PORT})" || echo -e "  No listening ports detected."
    fi

    echo -e "\n${BLUE}--- HARDWARE NETWORK CONNECTIVITY ---${NC}"
    echo -n "  HIKROBOT Camera (${CAMERA_IP}): "
    if ping -c 1 -W 1 "${CAMERA_IP}" >/dev/null 2>&1; then
        echo -e "${GREEN}REACHABLE${NC}"
    else
        echo -e "${RED}UNREACHABLE${NC} (check GigE cable / subnet 192.168.10.x)"
    fi

    echo -n "  Siemens S7-1200 PLC (${PLC_IP}): "
    if ping -c 1 -W 1 "${PLC_IP}" >/dev/null 2>&1; then
        echo -e "${GREEN}REACHABLE${NC}"
    else
        echo -e "${YELLOW}UNREACHABLE${NC} (check PLC cable / static route)"
    fi

    echo -e "\n${BLUE}--- PLC WRITE CONFIGURATION ---${NC}"
    if [ -f "${SYSTEM_CONFIG}" ]; then
        if grep -Eq '"enable_real_writes"[[:space:]]*:[[:space:]]*true' "${SYSTEM_CONFIG}"; then
            echo -e "  system_config.json plc.enable_real_writes: ${YELLOW}true (REAL WRITES)${NC}"
        else
            echo -e "  system_config.json plc.enable_real_writes: false (dry-run unless --plc-enable-writes is passed)"
        fi
    fi
    if grep -q -- "--plc-enable-writes" "${SCRIPT_DIR}/main.service" "${SCRIPT_DIR}/scripts/start_vision_gui.sh" 2>/dev/null; then
        echo -e "  --plc-enable-writes in start command: ${YELLOW}YES${NC}"
    else
        echo -e "  --plc-enable-writes in start command: no"
    fi
    echo -e "  Live state (write mode, requested / confirmed output): dashboard PLC panel or journalctl -t gunny_balls_vision"

    echo -e "\n${BLUE}--- AUTOSTART PROFILE ---${NC}"
    if [ -f "${AUTOSTART_FILE}" ]; then
        echo -e "  Desktop Autostart GUI: ${GREEN}INSTALLED${NC} (${AUTOSTART_FILE})"
    else
        echo -e "  Desktop Autostart GUI: ${YELLOW}NOT INSTALLED${NC}"
    fi
    echo -e "${BLUE}===================================================================${NC}"
}

cmd_enable_gui() {
    print_header
    echo -e "${YELLOW}[Configuration] Setting up 1-Action Boot for Physical HDMI Monitor...${NC}"
    require_target_user
    [ -f "${SCRIPT_DIR}/gunny-balls-vision.desktop" ] || die "gunny-balls-vision.desktop not found in ${SCRIPT_DIR}."
    [ -f "${SCRIPT_DIR}/scripts/start_vision_gui.sh" ] || die "scripts/start_vision_gui.sh not found."

    # 1. Unit files (dashboard at boot; main.service installed but disabled and blocked by its condition)
    install_units

    # 2. Disable main.service to prevent dual camera contention
    echo -e "  Disabling background main.service (prevents dual camera contention)..."
    sudo systemctl disable --now main.service || die "Could not disable/stop main.service."

    # 3. Enable the dashboard backend at boot and (re)start it now so updated backend code is loaded
    echo -e "  Enabling gunny-dashboard.service at boot..."
    sudo systemctl enable gunny-dashboard.service || die "Could not enable gunny-dashboard.service."
    sudo systemctl restart gunny-dashboard.service || die "gunny-dashboard.service failed to start (journalctl -u gunny-dashboard.service)."

    # 4. Install desktop autostart entry into user session
    mkdir -p "${HOME}/.config/autostart" || die "Cannot create ${HOME}/.config/autostart."
    cp -f "${SCRIPT_DIR}/gunny-balls-vision.desktop" "${AUTOSTART_FILE}" || die "Cannot install ${AUTOSTART_FILE}."
    chmod +x "${AUTOSTART_FILE}"
    chmod +x "${SCRIPT_DIR}/scripts/start_vision_gui.sh"
    echo -e "  Installed desktop autostart: ${AUTOSTART_FILE}"

    # 5. Unattended boot needs a graphical target and an automatically logged-in desktop session
    local target
    target=$(systemctl get-default 2>/dev/null || echo "unknown")
    if [ "${target}" != "graphical.target" ]; then
        echo -e "${YELLOW}  WARNING: default boot target is '${target}', not graphical.target: no desktop, so no monitor window.${NC}"
        echo -e "           Fix: sudo systemctl set-default graphical.target"
    fi
    local autologin
    autologin=$(autologin_status)
    echo -e "  Desktop auto-login: ${autologin}"
    case "${autologin}" in
        ENABLED*) ;;
        *) echo -e "${YELLOW}  WARNING: without auto-login the window only appears after someone logs in at the monitor.${NC}"
           echo -e "           Enable it with: bash ${SCRIPT_DIR}/gunny_system.sh enable-autologin" ;;
    esac

    echo -e "\n${GREEN}SUCCESS: Physical Monitor Boot Configuration Complete!${NC}"
    echo -e "On reboot/power-on with auto-login enabled:"
    echo -e "  1. Dashboard starts automatically at http://${JETSON_IP}:${DASHBOARD_PORT}"
    echo -e "  2. Vision window opens automatically on physical HDMI monitor"
    echo -e "  3. HIKROBOT camera, YOLO tracking, and PLC integration activate"
    echo -e "  4. Zero dual-camera conflicts (main.service disabled and blocked while autostart is installed)."
    echo -e "To start the GUI pipeline now without rebooting: log in on the monitor, or run 'bash ${SCRIPT_DIR}/gunny_system.sh start' in a desktop terminal."
}

cmd_enable_headless() {
    print_header
    echo -e "${YELLOW}[Configuration] Setting up 1-Action Boot for Headless Cabinet...${NC}"
    require_target_user

    # 1. Remove desktop autostart (also lifts main.service's ConditionPathExists block)
    rm -f "${AUTOSTART_FILE}" || die "Cannot remove ${AUTOSTART_FILE}."
    echo -e "  Removed desktop autostart."

    # 2. Stop a running GUI launcher / vision process so the service can take the camera
    if pgrep -f "scripts/start_vision_gui.sh" >/dev/null 2>&1; then
        echo -e "  Stopping running GUI launcher..."
        pkill -TERM -f "scripts/start_vision_gui.sh" 2>/dev/null || true
    fi
    if ! wait_for_vision_exit; then
        die "A vision process still holds ${VISION_LOCK}; stop it first (bash ${SCRIPT_DIR}/gunny_system.sh stop) and run enable-headless again."
    fi

    # 3. Enable both systemd services and start them now
    install_units
    echo -e "  Enabling gunny-dashboard.service and main.service..."
    sudo systemctl enable gunny-dashboard.service || die "Could not enable gunny-dashboard.service."
    sudo systemctl restart gunny-dashboard.service || die "gunny-dashboard.service failed to start (journalctl -u gunny-dashboard.service)."
    sudo systemctl enable main.service || die "Could not enable main.service."
    sudo systemctl restart main.service || die "main.service failed to start (journalctl -u main.service)."

    echo -e "\n${GREEN}SUCCESS: Headless Cabinet Boot Configuration Complete!${NC}"
    echo -e "On reboot/power-on:"
    echo -e "  1. Dashboard backend and headless vision service start automatically"
    echo -e "  2. Access live telemetry and controls at http://${JETSON_IP}:${DASHBOARD_PORT}"
    echo -e "  Logs: journalctl -u main.service -f"
}

cmd_enable_autologin() {
    print_header
    echo -e "${YELLOW}[Configuration] Enabling automatic desktop login for '${TARGET_USER}' (GUI mode)...${NC}"
    require_target_user
    if [ ! -f "${GDM_CONF}" ]; then
        die "${GDM_CONF} not found: the display manager is not GDM3 ($(autologin_status)). Configure auto-login for '${TARGET_USER}' in the installed display manager's settings."
    fi
    case "$(autologin_status)" in
        ENABLED*) echo -e "${GREEN}Auto-login is already enabled.${NC}"; return 0 ;;
    esac
    local backup tmp
    backup="${GDM_CONF}.gunny-bak.$(date +%Y%m%d%H%M%S)"
    tmp=$(mktemp) || die "mktemp failed."
    # Drop existing (uncommented) auto-login keys and set them in the [daemon] section
    awk -v user="${TARGET_USER}" '
        /^[[:space:]]*AutomaticLoginEnable[[:space:]]*=/ { next }
        /^[[:space:]]*AutomaticLogin[[:space:]]*=/ { next }
        { print }
        /^\[daemon\][[:space:]]*$/ && !done { print "AutomaticLoginEnable=true"; print "AutomaticLogin=" user; done = 1 }
        END { if (!done) { print "[daemon]"; print "AutomaticLoginEnable=true"; print "AutomaticLogin=" user } }
    ' "${GDM_CONF}" > "${tmp}" || { rm -f "${tmp}"; die "Could not prepare the new ${GDM_CONF}."; }
    sudo cp -a "${GDM_CONF}" "${backup}" || { rm -f "${tmp}"; die "Could not back up ${GDM_CONF}."; }
    sudo install -m 644 "${tmp}" "${GDM_CONF}" || { rm -f "${tmp}"; die "Could not write ${GDM_CONF}."; }
    rm -f "${tmp}"
    echo -e "  Backup: ${backup}"
    echo -e "  Now: $(autologin_status)"
    echo -e "${GREEN}Auto-login takes effect at the next boot.${NC}"
}

cmd_logs() {
    print_header
    echo -e "${YELLOW}Streaming live system logs (Press Ctrl+C to exit)...${NC}"
    # Same identifiers in both modes: gunny_balls_vision (main.service or GUI vision process),
    # gunny_vision_gui (GUI launcher), gunny_dashboard (backend)
    journalctl -f -t gunny_dashboard -t gunny_balls_vision -t gunny_vision_gui
}

case "$1" in
    start)
        shift
        cmd_start "$@"
        ;;
    start-headless)
        cmd_start_headless
        ;;
    stop)
        cmd_stop
        ;;
    status)
        cmd_status
        ;;
    restart)
        cmd_stop
        sleep 2
        cmd_start
        ;;
    enable-gui)
        cmd_enable_gui
        ;;
    enable-headless)
        cmd_enable_headless
        ;;
    enable-autologin)
        cmd_enable_autologin
        ;;
    logs)
        cmd_logs
        ;;
    *)
        print_header
        echo "Usage: $0 {start|start-headless|stop|status|restart|enable-gui|enable-headless|enable-autologin|logs}"
        echo ""
        echo "  start            : Start dashboard service and launch GUI vision on physical monitor"
        echo "  start-headless   : Start dashboard and headless vision service"
        echo "  stop             : Cleanly stop all vision and dashboard services and processes"
        echo "  status           : Display detailed status of mode, services, processes, ports, hardware, PLC writes"
        echo "  restart          : Cleanly restart the system"
        echo "  enable-gui       : Configure boot for physical monitor (desktop autostart; main.service disabled)"
        echo "  enable-headless  : Configure boot for headless cabinet (systemd services; autostart removed)"
        echo "  enable-autologin : Log '${TARGET_USER}' into the desktop automatically at boot (GDM3, with backup)"
        echo "  logs             : Follow journald logs for dashboard and vision (GUI and headless)"
        exit 1
        ;;
esac
