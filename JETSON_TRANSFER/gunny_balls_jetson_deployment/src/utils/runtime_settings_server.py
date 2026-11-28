#!/usr/bin/env python3
"""
Runtime Settings Control Server
===============================
Standard-library UDP IPC server for live parameter updates.
Binds to 127.0.0.1:9098 and processes commands from dashboard backend.
Has ZERO third-party dependencies (no numpy, cv2, or torch).
"""

from __future__ import annotations

import os
import sys
import json
import time
import socket
import logging
import threading
from typing import Dict, Any, Optional

logger = logging.getLogger("GunnyBall.RuntimeSettingsServer")
DEFAULT_CONTROL_PORT = 9098


class RuntimeSettingsServer:
    """
    Non-blocking local loopback UDP server receiving settings mutation commands
    from the dashboard backend on 127.0.0.1:9098.
    Applies live settings directly to camera, inference worker, and PLC trigger
    without creating a secondary camera connection.
    """
    def __init__(self, runner: Any, host: str = "127.0.0.1", port: int = DEFAULT_CONTROL_PORT) -> None:
        self.runner = runner
        self.host = host
        self.port = port
        self.running = False
        self._socket: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if self.running:
            return True
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
            sock.settimeout(0.5)
            self._socket = sock
            self.running = True
            self._thread = threading.Thread(
                target=self._server_loop,
                name="RuntimeSettingsServer",
                daemon=True
            )
            self._thread.start()
            logger.info(f"[SettingsServer] Live settings control server listening on udp://{self.host}:{self.port}")
            return True
        except Exception as exc:
            logger.warning(f"[SettingsServer] Could not start settings control server on {self.host}:{self.port}: {exc}")
            return False

    def stop(self) -> None:
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._socket:
            try:
                self._socket.close()
            except Exception:
                pass
            self._socket = None

    def _server_loop(self) -> None:
        while self.running:
            if not self._socket:
                break
            try:
                data, addr = self._socket.recvfrom(65536)
                if not data:
                    continue
                req = json.loads(data.decode("utf-8"))
                action = req.get("action")
                if action == "update_settings":
                    res = self.runner.apply_live_settings(req.get("settings", {}))
                elif action == "get_settings":
                    res = {
                        "status": "success",
                        "settings": self.runner.get_live_settings_dict(),
                    }
                elif action == "restart_vision":
                    # Controlled restart (e.g. to apply a pending imgsz change): the runner leaves its
                    # loop with cleanup and the supervising service / GUI launcher starts it again.
                    if hasattr(self.runner, "request_restart"):
                        res = self.runner.request_restart(str(req.get("reason") or "dashboard request"))
                    else:
                        res = {"status": "error", "message": "Runner does not support controlled restart"}
                else:
                    res = {"status": "error", "message": f"Unknown action: {action}"}

                resp_bytes = json.dumps(res).encode("utf-8")
                self._socket.sendto(resp_bytes, addr)
            except socket.timeout:
                continue
            except OSError:
                break
            except Exception as exc:
                if self.running:
                    logger.warning(f"[SettingsServer] Error processing control packet: {exc}")
