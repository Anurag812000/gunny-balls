#!/bin/bash
# =============================================================================
# Gunny Balls Vision System — Desktop Session GUI Launcher
# =============================================================================
# Launches the live vision pipeline with an OpenCV GUI window in the logged-in
# desktop session. Connects to the HIKROBOT camera, runs YOLO ball tracking,
# connects to the Siemens S7-1200 PLC (writes stay DISABLED: no
# --plc-enable-writes), and publishes telemetry to the dashboard on UDP 9099.
#
# Behaviour:
#   - Refuses to start a competing vision instance (main.service or another
#     main.py holding /tmp/gunny_balls_vision.lock, or another launcher).
#   - Stops main.service only via non-interactive sudo (sudo -n); never waits
#     on a hidden password prompt. If it cannot, it reports and exits.
#   - Uses the existing DISPLAY / XAUTHORITY; does not invent display settings.
#   - Verifies that OpenCV in the selected Python can open a GUI window, waiting
#     up to GUNNY_GUI_DISPLAY_WAIT_SEC for the display right after login.
#   - main.py itself waits for the camera (model loaded once). The launcher
#     restarts main.py after a failure exit (camera lost for 30 s, runtime
#     error) or a controlled restart (exit 75), one process at a time, with a
#     back-off of 5 s doubling to 60 s while starts keep failing quickly.
#     Exit code 0 (operator closed the window, or another instance holds the
#     lock) ends the loop.
#   - SIGTERM / SIGHUP (and SIGINT from a terminal) stop the loop and the
#     vision process. Use SIGTERM to stop a launcher running in the background:
#     bash only traps SIGINT if it was not already ignored when the shell started.
#
# Optional environment:
#   GUNNY_GUI_MAX_ATTEMPTS  0 = unlimited (default), N = give up after N starts
#   GUNNY_GUI_DISPLAY_WAIT_SEC  seconds to wait for a usable display (default 120)
#
# Logs: ${XDG_STATE_HOME:-~/.local/state}/gunny_balls/vision_gui.log (launcher + vision output)
#       and the system journal: journalctl -t gunny_vision_gui (launcher)
#       and journalctl -t gunny_balls_vision (vision process, same as main.service)
# =============================================================================

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

RETRY_DELAY_MIN_SEC=5
RETRY_DELAY_MAX_SEC=60
# A run at least this long counts as a successful start (resets the back-off)
STABLE_RUN_SEC=120
RESTART_EXIT_CODE=75
DISPLAY_WAIT_SEC="${GUNNY_GUI_DISPLAY_WAIT_SEC:-120}"
SERVICE_NAME="main.service"
# Must match acquire_instance_lock() in main.py (uses /tmp when it exists)
VISION_LOCK="/tmp/gunny_balls_vision.lock"
LAUNCHER_LOCK="${XDG_RUNTIME_DIR:-/tmp}/gunny_vision_gui_launcher.lock"
MAX_ATTEMPTS="${GUNNY_GUI_MAX_ATTEMPTS:-0}"

STOP_REQUESTED=0
CHILD_PID=""
SLEEP_PID=""

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
LOG_DIR="${XDG_STATE_HOME:-${HOME}/.local/state}/gunny_balls"
LOG_FILE="${LOG_DIR}/vision_gui.log"
if ! mkdir -p "${LOG_DIR}" 2>/dev/null || ! touch "${LOG_FILE}" 2>/dev/null; then
    LOG_FILE="/tmp/gunny_vision_gui_${USER:-$(id -un)}.log"
    touch "${LOG_FILE}" 2>/dev/null || LOG_FILE=""
fi
# Simple size cap: keep one previous log of up to ~10 MB
if [ -n "${LOG_FILE}" ] && [ -f "${LOG_FILE}" ]; then
    LOG_SIZE=$(stat -c %s "${LOG_FILE}" 2>/dev/null || echo 0)
    if [ "${LOG_SIZE}" -gt 10485760 ]; then
        mv -f "${LOG_FILE}" "${LOG_FILE}.1" 2>/dev/null || true
    fi
fi

if [ -t 1 ]; then
    INTERACTIVE=1
else
    INTERACTIVE=0
fi

log() {
    local level="$1"
    shift
    local line
    line="[GunnyBall.GUI] $(date '+%Y-%m-%d %H:%M:%S') [${level}] $*"
    echo "${line}" >&2
    if [ -n "${LOG_FILE}" ]; then
        echo "${line}" >>"${LOG_FILE}" 2>/dev/null || true
    fi
    if command -v logger >/dev/null 2>&1; then
        logger -t gunny_vision_gui -- "[${level}] $*" 2>/dev/null || true
    fi
    return 0
}

# Vision process output: log file and, when available, the journal under the same identifier as
# main.service, so `journalctl -t gunny_balls_vision` shows the vision logs in GUI and headless mode.
vision_log_sink() {
    if command -v logger >/dev/null 2>&1; then
        tee -a "${LOG_FILE}" | logger -t gunny_balls_vision 2>/dev/null
    else
        cat >>"${LOG_FILE}"
    fi
}

notify_user() {
    # Best-effort desktop notification so an operator at the monitor sees why nothing started
    if [ -n "${DISPLAY:-}" ] && command -v notify-send >/dev/null 2>&1; then
        timeout 5 notify-send -u critical "Gunny Balls Vision" "$*" >/dev/null 2>&1 || true
    fi
}

fatal() {
    log ERROR "$*"
    notify_user "$*"
    exit 1
}

# -----------------------------------------------------------------------------
# Child process control and signal handling
# -----------------------------------------------------------------------------
stop_child() {
    if [ -z "${CHILD_PID}" ] || ! kill -0 "${CHILD_PID}" 2>/dev/null; then
        return 0
    fi
    log INFO "Sending SIGINT to vision process (PID ${CHILD_PID})..."
    kill -INT "${CHILD_PID}" 2>/dev/null || true
    local i
    for i in $(seq 1 20); do
        kill -0 "${CHILD_PID}" 2>/dev/null || return 0
        sleep 0.5
    done
    log WARN "Vision process did not exit after SIGINT; sending SIGTERM..."
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    for i in $(seq 1 10); do
        kill -0 "${CHILD_PID}" 2>/dev/null || return 0
        sleep 0.5
    done
    log WARN "Vision process still running; sending SIGKILL (shutdown cleanup in main.py will not run)."
    kill -KILL "${CHILD_PID}" 2>/dev/null || true
    return 0
}

on_signal() {
    STOP_REQUESTED=1
    log INFO "Stop requested; stopping launcher and vision process."
    if [ -n "${SLEEP_PID}" ]; then
        kill "${SLEEP_PID}" 2>/dev/null || true
    fi
    stop_child
}

on_exit() {
    stop_child
}

trap on_signal INT TERM HUP
trap on_exit EXIT

# -----------------------------------------------------------------------------
# Single launcher instance
# -----------------------------------------------------------------------------
if command -v flock >/dev/null 2>&1; then
    if { : >>"${LAUNCHER_LOCK}"; } 2>/dev/null && exec 9>>"${LAUNCHER_LOCK}"; then
        if ! flock -n 9; then
            fatal "Another start_vision_gui.sh launcher is already running (lock: ${LAUNCHER_LOCK}). Not starting a second one."
        fi
    else
        log WARN "Cannot open launcher lock ${LAUNCHER_LOCK}; continuing (main.py instance lock still applies)."
    fi
else
    log WARN "'flock' not found; cannot guard against duplicate launchers (main.py instance lock still applies)."
fi

case "${MAX_ATTEMPTS}" in
    ''|*[!0-9]*) fatal "GUNNY_GUI_MAX_ATTEMPTS must be a non-negative integer (got '${MAX_ATTEMPTS}')." ;;
esac
case "${DISPLAY_WAIT_SEC}" in
    ''|*[!0-9]*) fatal "GUNNY_GUI_DISPLAY_WAIT_SEC must be a non-negative integer (got '${DISPLAY_WAIT_SEC}')." ;;
esac

# -----------------------------------------------------------------------------
# Runtime environment (existing Jetson paths preserved)
# -----------------------------------------------------------------------------
export PYTHONUNBUFFERED=1
export PATH="/home/vedant/yolo-env/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:${PATH}"
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    export LD_LIBRARY_PATH="/home/vedant/yolo-env/lib/python3.10/site-packages/nvidia/cu12/lib:/usr/local/cuda/lib64:/opt/MVS/lib/aarch64:${LD_LIBRARY_PATH}"
else
    export LD_LIBRARY_PATH="/home/vedant/yolo-env/lib/python3.10/site-packages/nvidia/cu12/lib:/usr/local/cuda/lib64:/opt/MVS/lib/aarch64"
fi
# Normally exported by the MVS installer's /etc/profile.d script; same default as main.service
export MVCAM_COMMON_RUNENV="${MVCAM_COMMON_RUNENV:-/opt/MVS/lib}"

# Select Python environment with CUDA PyTorch support
if [ -x "/home/vedant/yolo-env/bin/python" ]; then
    PYTHON_EXEC="/home/vedant/yolo-env/bin/python"
elif [ -x "${PROJECT_DIR}/.venv/bin/python" ]; then
    PYTHON_EXEC="${PROJECT_DIR}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_EXEC="$(command -v python3)"
else
    fatal "Python 3 executable not found (expected /home/vedant/yolo-env/bin/python)."
fi

# -----------------------------------------------------------------------------
# Preflight: required project files (permanent errors are not retried)
# -----------------------------------------------------------------------------
[ -f "${PROJECT_DIR}/main.py" ] || fatal "main.py not found in ${PROJECT_DIR}."
[ -f "${PROJECT_DIR}/final_model.pt" ] || fatal "Model weights not found: ${PROJECT_DIR}/final_model.pt"
[ -f "${PROJECT_DIR}/gunny_balls_jetson_deployment/config/detection_regions_live.json" ] || \
    fatal "Detection regions config not found: ${PROJECT_DIR}/gunny_balls_jetson_deployment/config/detection_regions_live.json"
if [ ! -d "/opt/MVS/lib/aarch64" ]; then
    log WARN "/opt/MVS/lib/aarch64 not found; the HIKROBOT MVS SDK may fail to load."
fi

# -----------------------------------------------------------------------------
# Display environment: use what the desktop session provides; do not invent it
# -----------------------------------------------------------------------------
if [ -z "${DISPLAY:-}" ]; then
    if [ -n "${WAYLAND_DISPLAY:-}" ]; then
        fatal "Only WAYLAND_DISPLAY is set (DISPLAY is empty). main.py opens the OpenCV window only when DISPLAY is set. Log in to an X11/Xorg desktop session, or run headless: bash ${PROJECT_DIR}/gunny_system.sh start-headless"
    fi
    fatal "DISPLAY is not set: this is not a graphical desktop session (e.g. SSH). Start from the Jetson desktop (autostart), set DISPLAY/XAUTHORITY explicitly for the logged-in session, or run headless: bash ${PROJECT_DIR}/gunny_system.sh start-headless"
fi
if [ -z "${XAUTHORITY:-}" ] && [ -f "${HOME}/.Xauthority" ]; then
    # Previous behaviour, kept only when the file really exists
    export XAUTHORITY="${HOME}/.Xauthority"
fi
if [ -n "${XAUTHORITY:-}" ] && [ ! -r "${XAUTHORITY}" ]; then
    log WARN "XAUTHORITY=${XAUTHORITY} is not readable; the X server may refuse the OpenCV window."
fi

# -----------------------------------------------------------------------------
# Conflict checks
# -----------------------------------------------------------------------------
ensure_service_not_running() {
    command -v systemctl >/dev/null 2>&1 || return 0
    if systemctl is-active --quiet "${SERVICE_NAME}" 2>/dev/null; then
        log INFO "${SERVICE_NAME} (headless vision) is active; stopping it with non-interactive sudo..."
        if ! sudo -n systemctl stop "${SERVICE_NAME}" 2>/dev/null; then
            fatal "${SERVICE_NAME} is running and cannot be stopped without a password. To use GUI mode, run once in a terminal: bash ${PROJECT_DIR}/gunny_system.sh enable-gui   (or: sudo systemctl disable --now ${SERVICE_NAME})"
        fi
        if systemctl is-active --quiet "${SERVICE_NAME}" 2>/dev/null; then
            fatal "${SERVICE_NAME} is still active after stop; refusing to start a competing vision instance."
        fi
        log INFO "${SERVICE_NAME} stopped."
    fi
    if systemctl is-enabled --quiet "${SERVICE_NAME}" 2>/dev/null; then
        log WARN "${SERVICE_NAME} is enabled and will start again at boot, competing with GUI mode. Run: bash ${PROJECT_DIR}/gunny_system.sh enable-gui"
    fi
    return 0
}

vision_instance_running() {
    # True if another process holds main.py's instance lock
    command -v flock >/dev/null 2>&1 || return 1
    [ -e "${VISION_LOCK}" ] || return 1
    if flock -n "${VISION_LOCK}" true 2>/dev/null; then
        return 1
    fi
    return 0
}

ensure_no_vision_instance() {
    if [ -e "${VISION_LOCK}" ] && [ ! -w "${VISION_LOCK}" ]; then
        fatal "Instance lock ${VISION_LOCK} is not writable by $(id -un) (left by another user, e.g. a sudo run). main.py would refuse to start. Remove it: sudo rm ${VISION_LOCK}"
    fi
    if vision_instance_running; then
        fatal "Another Gunny Balls vision process already holds ${VISION_LOCK}. Not starting a competing instance. Check: pgrep -af main.py"
    fi
    return 0
}

# -----------------------------------------------------------------------------
# OpenCV GUI capability check (reports the limitation instead of pretending)
# -----------------------------------------------------------------------------
check_opencv_gui() {
    log INFO "Checking OpenCV GUI support with ${PYTHON_EXEC} on DISPLAY=${DISPLAY}..."
    local probe_output probe_rc
    local timeout_cmd=()
    if command -v timeout >/dev/null 2>&1; then
        timeout_cmd=(timeout 60)
    fi
    # Probe script kept in a single-quoted string (contains no single quotes)
    local probe_py='
import sys
try:
    import cv2
except Exception as exc:
    print(f"OpenCV import failed: {exc}")
    sys.exit(3)
gui_lines = [l.strip() for l in cv2.getBuildInformation().splitlines()
             if l.strip().startswith(("GUI", "GTK", "QT", "Wayland", "VTK"))]
print(f"OpenCV {cv2.__version__} build: " + ("; ".join(gui_lines) or "no GUI section reported"))
try:
    cv2.namedWindow("gunny_gui_probe", cv2.WINDOW_NORMAL)
    cv2.waitKey(1)
    cv2.destroyWindow("gunny_gui_probe")
    cv2.waitKey(1)
except cv2.error as exc:
    print(f"OpenCV cannot create a window: {exc}")
    sys.exit(4)
sys.exit(0)
'
    probe_output=$("${timeout_cmd[@]}" "${PYTHON_EXEC}" -c "${probe_py}" 2>&1)
    probe_rc=$?
    log INFO "${probe_output//$'\n'/ | }"
    case "${probe_rc}" in
        0) log INFO "OpenCV GUI check passed." ;;
        3) fatal "OpenCV is not importable in ${PYTHON_EXEC}; the vision pipeline cannot run." ;;
        4) fatal "OpenCV in ${PYTHON_EXEC} has no usable GUI backend (headless build?). The monitor window cannot be shown. Use headless mode and the dashboard: bash ${PROJECT_DIR}/gunny_system.sh enable-headless" ;;
        124) log WARN "OpenCV GUI check timed out on DISPLAY=${DISPLAY}; the display is not responding (yet)."; return 1 ;;
        *) log WARN "OpenCV could not open a window on DISPLAY=${DISPLAY} (exit ${probe_rc})."; return 1 ;;
    esac
    return 0
}

# Right after an autostart login the X server / session may not accept windows yet: retry for a
# bounded time instead of giving up on the first attempt (permanent problems above are still fatal).
wait_for_opencv_gui() {
    local deadline=$(( $(date +%s) + DISPLAY_WAIT_SEC ))
    while ! check_opencv_gui; do
        [ "${STOP_REQUESTED}" -ne 0 ] && exit 0
        if [ "$(date +%s)" -ge "${deadline}" ]; then
            fatal "OpenCV could not open a window on DISPLAY=${DISPLAY} within ${DISPLAY_WAIT_SEC}s. Check that the desktop session is logged in and XAUTHORITY is correct."
        fi
        log WARN "Display not ready; retrying the OpenCV window check in 5s..."
        sleep 5 &
        SLEEP_PID=$!
        wait "${SLEEP_PID}" 2>/dev/null || true
        SLEEP_PID=""
    done
}

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
cd "${PROJECT_DIR}" || fatal "Cannot cd to ${PROJECT_DIR}"

log INFO "Starting Gunny Balls Live GUI Vision launcher"
log INFO "Display           : DISPLAY=${DISPLAY} XAUTHORITY=${XAUTHORITY:-<unset>} SESSION=${XDG_SESSION_TYPE:-unknown}"
log INFO "Python Interpreter: ${PYTHON_EXEC}"
log INFO "Working Directory : ${PROJECT_DIR}"
log INFO "Log file          : ${LOG_FILE:-<none>}"
log INFO "Retry policy      : ${RETRY_DELAY_MIN_SEC}-${RETRY_DELAY_MAX_SEC}s back-off, max attempts=${MAX_ATTEMPTS} (0 = unlimited)"

ensure_service_not_running
ensure_no_vision_instance
wait_for_opencv_gui

attempt=0
retry_delay="${RETRY_DELAY_MIN_SEC}"
while [ "${STOP_REQUESTED}" -eq 0 ]; do
    attempt=$((attempt + 1))
    ensure_service_not_running
    ensure_no_vision_instance

    log INFO "Launching vision pipeline (attempt ${attempt})..."
    start_ts=$(date +%s)
    if [ "${INTERACTIVE}" -eq 1 ] || [ -z "${LOG_FILE}" ]; then
        "${PYTHON_EXEC}" -u "${PROJECT_DIR}/main.py" \
            --camera-ip 192.168.10.10 \
            --exposure-us 35000 \
            --gain-db 3.0 \
            --conf 0.10 \
            --iou 0.68 \
            --imgsz 512 \
            --plc-host 192.168.10.2 \
            --plc-port 502 \
            --plc-unit-id 1 \
            --plc-register 0 \
            --plc-value 1 \
            --plc-enable-trigger \
            --plc-enable-writes \
            --enable-telemetry \
            --telemetry-port 9099 \
            --max-reconnect-attempts 0 \
            --camera-stall-timeout 30 \
            "$@" &
    else
        "${PYTHON_EXEC}" -u "${PROJECT_DIR}/main.py" \
            --camera-ip 192.168.10.10 \
            --exposure-us 35000 \
            --gain-db 3.0 \
            --conf 0.10 \
            --iou 0.68 \
            --imgsz 512 \
            --plc-host 192.168.10.2 \
            --plc-port 502 \
            --plc-unit-id 1 \
            --plc-register 0 \
            --plc-value 1 \
            --plc-enable-trigger \
            --plc-enable-writes \
            --enable-telemetry \
            --telemetry-port 9099 \
            --max-reconnect-attempts 0 \
            --camera-stall-timeout 30 \
            "$@" > >(vision_log_sink) 2>&1 &
    fi
    CHILD_PID=$!

    # wait returns early when a trapped signal arrives; keep waiting until the child is really gone
    rc=0
    wait "${CHILD_PID}"
    rc=$?
    while kill -0 "${CHILD_PID}" 2>/dev/null; do
        wait "${CHILD_PID}"
        rc=$?
    done
    CHILD_PID=""

    if [ "${STOP_REQUESTED}" -ne 0 ]; then
        log INFO "Vision process stopped on request (exit ${rc})."
        break
    fi

    case "${rc}" in
        0)
            if vision_instance_running; then
                log WARN "main.py exited because another vision instance holds ${VISION_LOCK}. Not restarting."
            else
                log INFO "Vision pipeline exited normally (window closed by operator). Not restarting."
            fi
            exit 0
            ;;
        130|143)
            log INFO "Vision process was terminated by a signal (exit ${rc}). Not restarting."
            exit 0
            ;;
        "${RESTART_EXIT_CODE}")
            # Controlled restart requested from the dashboard (e.g. pending image size): restart promptly
            log INFO "Vision process exited for a controlled restart (exit ${rc}); restarting."
            retry_delay="${RETRY_DELAY_MIN_SEC}"
            sleep 2 &
            SLEEP_PID=$!
            wait "${SLEEP_PID}" 2>/dev/null || true
            SLEEP_PID=""
            ;;
        *)
            if [ "${MAX_ATTEMPTS}" -gt 0 ] && [ "${attempt}" -ge "${MAX_ATTEMPTS}" ]; then
                fatal "Vision pipeline failed (exit ${rc}) after ${attempt} attempt(s); giving up. See ${LOG_FILE:-the journal} (camera at 192.168.10.10 reachable? MVS SDK loaded?)."
            fi
            # Back-off while starts keep failing quickly (each start loads the model); reset after a stable run
            run_sec=$(( $(date +%s) - start_ts ))
            if [ "${run_sec}" -ge "${STABLE_RUN_SEC}" ]; then
                retry_delay="${RETRY_DELAY_MIN_SEC}"
            fi
            log WARN "Vision pipeline exited with code ${rc} after ${run_sec}s (camera lost, SDK or runtime error). Retrying in ${retry_delay}s... See ${LOG_FILE:-the journal}."
            sleep "${retry_delay}" &
            SLEEP_PID=$!
            wait "${SLEEP_PID}" 2>/dev/null || true
            SLEEP_PID=""
            retry_delay=$(( retry_delay * 2 ))
            [ "${retry_delay}" -gt "${RETRY_DELAY_MAX_SEC}" ] && retry_delay="${RETRY_DELAY_MAX_SEC}"
            ;;
    esac
done

log INFO "Launcher stopped."
exit 0
