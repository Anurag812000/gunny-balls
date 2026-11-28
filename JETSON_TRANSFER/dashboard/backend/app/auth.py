"""
Dashboard login (standard library only, no extra packages needed on the Jetson).

* Credentials live in ``auth_config.json`` next to the backend package (override with
  DASHBOARD_AUTH_FILE). Only a salted PBKDF2-SHA256 hash of the password is stored.
* A successful login sets an HttpOnly session cookie signed with HMAC-SHA256. The signing
  secret is generated on first start and saved in the same file (never shipped in the code).
* Every /api route except login/logout/session/health, the MJPEG stream and the telemetry
  WebSocket require a valid session. The static web page itself stays public so the
  login screen can load.

Change the login (run on the Jetson, from dashboard/backend):
    .venv/bin/python -m app.auth set-login <username>
"""

from __future__ import annotations

import base64
import getpass
import hashlib
import hmac
import json
import logging
import os
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("GunnyBall.Backend.Auth")

COOKIE_NAME = "gunny_session"
PBKDF2_ITERATIONS = 200_000
DEFAULT_SESSION_HOURS = 12.0

# Routes reachable without a session (the login flow itself and the health probe)
PUBLIC_API_PATHS = {"/api/login", "/api/logout", "/api/session", "/api/health"}

# Simple brute-force brake: after MAX_FAILURES wrong logins from one address within
# FAILURE_WINDOW_SEC, further attempts from that address are refused for LOCKOUT_SEC.
MAX_FAILURES = 5
FAILURE_WINDOW_SEC = 300.0
LOCKOUT_SEC = 60.0

DEFAULT_AUTH_FILE = Path(__file__).resolve().parent.parent / "auth_config.json"

_lock = threading.Lock()
_config_cache: Optional[Dict[str, Any]] = None
_failures: Dict[str, list] = {}


def auth_enabled() -> bool:
    """Login is on unless DASHBOARD_AUTH_ENABLED is set to 0/false (used by the unit tests)."""
    return os.environ.get("DASHBOARD_AUTH_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")


def auth_file_path() -> Path:
    return Path(os.environ.get("DASHBOARD_AUTH_FILE", str(DEFAULT_AUTH_FILE))).resolve()


def hash_password(password: str, salt_hex: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), iterations).hex()


def _write_config(path: Path, cfg: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def load_config() -> Dict[str, Any]:
    """Load (and cache) the credential file; create the signing secret on first use."""
    global _config_cache
    with _lock:
        if _config_cache is not None:
            return _config_cache
        path = auth_file_path()
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for key in ("username", "salt", "password_hash"):
            if not cfg.get(key):
                raise RuntimeError(f"{path}: missing '{key}'")
        if not cfg.get("secret"):
            cfg["secret"] = secrets.token_hex(32)
            try:
                _write_config(path, cfg)
                logger.info(f"Generated a new session signing secret in {path}")
            except OSError as exc:
                # Sessions still work until the next restart; they just won't survive it.
                logger.warning(f"Could not save the session secret to {path}: {exc}")
        _config_cache = cfg
        return cfg


def reset_cache() -> None:
    global _config_cache
    with _lock:
        _config_cache = None
        _failures.clear()


def session_max_age() -> int:
    try:
        hours = float(load_config().get("session_hours", DEFAULT_SESSION_HOURS))
    except Exception:
        hours = DEFAULT_SESSION_HOURS
    return int(max(0.1, hours) * 3600)


def check_credentials(username: str, password: str) -> bool:
    cfg = load_config()
    iterations = int(cfg.get("iterations", PBKDF2_ITERATIONS))
    expected = cfg["password_hash"]
    given = hash_password(password or "", cfg["salt"], iterations)
    user_ok = hmac.compare_digest((username or "").strip().encode(), str(cfg["username"]).encode())
    pass_ok = hmac.compare_digest(given, expected)
    return user_ok and pass_ok


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_session_token(username: str) -> str:
    cfg = load_config()
    payload = _b64(json.dumps({"u": username, "exp": int(time.time()) + session_max_age()}).encode())
    sig = _b64(hmac.new(bytes.fromhex(cfg["secret"]), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def verify_session_token(token: Optional[str]) -> Optional[str]:
    """Return the username of a valid, unexpired token, else None."""
    if not token or "." not in token:
        return None
    try:
        cfg = load_config()
        payload, sig = token.split(".", 1)
        expected = _b64(hmac.new(bytes.fromhex(cfg["secret"]), payload.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected):
            return None
        data = json.loads(_unb64(payload))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        if data.get("u") != cfg["username"]:
            return None  # login was changed since this session was issued
        return str(data["u"])
    except Exception:
        return None


def login_blocked(client: str) -> float:
    """Seconds this address must still wait, or 0."""
    now = time.monotonic()
    with _lock:
        attempts = [t for t in _failures.get(client, []) if now - t < FAILURE_WINDOW_SEC]
        _failures[client] = attempts
        if len(attempts) >= MAX_FAILURES:
            wait = LOCKOUT_SEC - (now - attempts[-1])
            if wait > 0:
                return wait
            _failures[client] = []
    return 0.0


def record_failure(client: str) -> None:
    with _lock:
        _failures.setdefault(client, []).append(time.monotonic())


def clear_failures(client: str) -> None:
    with _lock:
        _failures.pop(client, None)


def cookie_value(cookie_header: str) -> Optional[str]:
    for part in (cookie_header or "").split(";"):
        name, _, value = part.strip().partition("=")
        if name == COOKIE_NAME:
            return value
    return None


def path_requires_login(path: str) -> bool:
    if not auth_enabled():
        return False
    if path.startswith("/api/"):
        return path not in PUBLIC_API_PATHS
    return path == "/api" or path.startswith("/ws/")


class AuthMiddleware:
    """Pure ASGI middleware (safe for the MJPEG StreamingResponse): 401 for HTTP API calls
    without a valid session, WebSocket refused (close 1008) before it is accepted."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or not path_requires_login(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        cookie_header = ""
        for key, value in scope.get("headers") or []:
            if key == b"cookie":
                cookie_header = value.decode("latin-1")
                break
        if verify_session_token(cookie_value(cookie_header)):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b'{"detail":"Login required"}'
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                        (b"cache-control", b"no-store")],
        })
        await send({"type": "http.response.body", "body": body})


def _cli_set_login(argv: list) -> int:
    if not argv:
        print("Usage: python -m app.auth set-login <username>")
        return 2
    username = argv[0].strip()
    pw1 = getpass.getpass("New password: ")
    pw2 = getpass.getpass("Repeat password: ")
    if not pw1 or pw1 != pw2:
        print("Passwords empty or not matching; nothing changed.")
        return 1
    path = auth_file_path()
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        cfg = {"session_hours": DEFAULT_SESSION_HOURS}
    cfg["username"] = username
    cfg["salt"] = secrets.token_hex(16)
    cfg["iterations"] = PBKDF2_ITERATIONS
    cfg["password_hash"] = hash_password(pw1, cfg["salt"])
    cfg["secret"] = secrets.token_hex(32)  # also logs out every existing session
    _write_config(path, cfg)
    print(f"Login updated in {path}. Restart the dashboard: sudo systemctl restart gunny-dashboard.service")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "set-login":
        sys.exit(_cli_set_login(sys.argv[2:]))
    print("Usage: python -m app.auth set-login <username>")
    sys.exit(2)
