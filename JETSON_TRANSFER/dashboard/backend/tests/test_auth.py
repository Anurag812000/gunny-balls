"""Dashboard login: credentials, session cookie, locked API routes and WebSocket."""
import asyncio
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import httpx

from app import auth
from app.main import app

AUTH_TEMPLATE = Path(__file__).resolve().parent.parent / "auth_config.json"


def _run(coro):
    return asyncio.run(coro)


async def _request(method, path, cookies=None, json_body=None, client_ip="10.0.0.5"):
    transport = httpx.ASGITransport(app=app, client=(client_ip, 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver", cookies=cookies) as c:
        return await c.request(method, path, json=json_body)


async def _websocket_first_message(path, cookie_header=None):
    """Drive the ASGI app with a websocket scope and return the first message it sends."""
    headers = [(b"cookie", cookie_header.encode())] if cookie_header else []
    scope = {"type": "websocket", "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": headers, "subprotocols": [], "client": ("10.0.0.5", 50000),
             "server": ("testserver", 80), "scheme": "ws", "root_path": "", "asgi": {"version": "3.0"}}
    inbox = asyncio.Queue()
    await inbox.put({"type": "websocket.connect"})
    sent = []

    async def receive():
        return await inbox.get()

    async def send(msg):
        sent.append(msg)

    task = asyncio.create_task(app(scope, receive, send))
    for _ in range(50):
        if sent:
            break
        await asyncio.sleep(0.02)
    await inbox.put({"type": "websocket.disconnect", "code": 1000})
    try:
        await asyncio.wait_for(task, 2)
    except Exception:
        task.cancel()
    return sent[0] if sent else None


class DashboardAuthTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.auth_file = os.path.join(self.tmpdir, "auth_config.json")
        shutil.copy(AUTH_TEMPLATE, self.auth_file)
        self._env = {k: os.environ.get(k) for k in ("DASHBOARD_AUTH_ENABLED", "DASHBOARD_AUTH_FILE")}
        os.environ["DASHBOARD_AUTH_ENABLED"] = "1"
        os.environ["DASHBOARD_AUTH_FILE"] = self.auth_file
        auth.reset_cache()

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        auth.reset_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _login(self, username="janyu@admin", password="admin@123", ip="10.0.0.5"):
        return _run(_request("POST", "/api/login", json_body={"username": username, "password": password}, client_ip=ip))

    def test_shipped_credentials_and_no_plaintext(self):
        text = AUTH_TEMPLATE.read_text()
        self.assertNotIn("admin@123", text)
        self.assertIn("janyu@admin", text)

    def test_correct_login_sets_httponly_cookie(self):
        r = self._login()
        self.assertEqual(r.status_code, 200)
        set_cookie = r.headers.get("set-cookie", "")
        self.assertIn(auth.COOKIE_NAME + "=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=lax", set_cookie)

    def test_wrong_password_and_wrong_user_refused(self):
        self.assertEqual(self._login(password="admin@124").status_code, 401)
        self.assertEqual(self._login(username="admin").status_code, 401)
        self.assertEqual(self._login(password="").status_code, 401)

    def test_api_locked_without_session(self):
        for method, path in [("GET", "/api/settings"), ("PATCH", "/api/settings"), ("GET", "/api/telemetry"),
                             ("GET", "/api/telemetry/status"), ("GET", "/api/stream/status"),
                             ("GET", "/api/frame.jpg"), ("GET", "/api/stream"), ("POST", "/api/vision/restart")]:
            r = _run(_request(method, path))
            self.assertEqual(r.status_code, 401, f"{method} {path} answered {r.status_code}")

    def test_public_routes(self):
        self.assertEqual(_run(_request("GET", "/api/health")).status_code, 200)
        r = _run(_request("GET", "/api/session"))
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["authenticated"])

    def test_session_unlocks_api_and_logout(self):
        token = self._login().cookies.get(auth.COOKIE_NAME)
        self.assertTrue(token)
        cookies = {auth.COOKIE_NAME: token}
        r = _run(_request("GET", "/api/session", cookies=cookies))
        self.assertTrue(r.json()["authenticated"])
        self.assertEqual(r.json()["username"], "janyu@admin")
        self.assertEqual(_run(_request("GET", "/api/stream/status", cookies=cookies)).status_code, 200)
        r = _run(_request("POST", "/api/logout", cookies=cookies))
        self.assertEqual(r.status_code, 200)
        self.assertIn('Max-Age=0', r.headers.get("set-cookie", ""))

    def test_tampered_and_expired_tokens_rejected(self):
        token = self._login().cookies.get(auth.COOKIE_NAME)
        payload, sig = token.split(".")
        forged = auth._b64(json.dumps({"u": "janyu@admin", "exp": int(time.time()) + 99999}).encode()) + "." + sig
        self.assertIsNone(auth.verify_session_token(forged))
        self.assertIsNone(auth.verify_session_token(token[:-2] + "xx"))
        cfg = auth.load_config()
        cfg["session_hours"] = -1  # clamps to 0.1 h; build an already-expired token by hand instead
        expired_payload = auth._b64(json.dumps({"u": "janyu@admin", "exp": int(time.time()) - 5}).encode())
        import hashlib
        import hmac
        expired_sig = auth._b64(hmac.new(bytes.fromhex(cfg["secret"]), expired_payload.encode(), hashlib.sha256).digest())
        self.assertIsNone(auth.verify_session_token(expired_payload + "." + expired_sig))
        self.assertEqual(auth.verify_session_token(token), "janyu@admin")

    def test_secret_generated_and_persisted(self):
        self._login()
        saved = json.loads(Path(self.auth_file).read_text())
        self.assertEqual(len(saved.get("secret", "")), 64)

    def test_lockout_after_repeated_failures(self):
        ip = "10.0.0.77"
        for _ in range(auth.MAX_FAILURES):
            self.assertEqual(self._login(password="nope", ip=ip).status_code, 401)
        self.assertEqual(self._login(ip=ip).status_code, 429)
        # another address is not affected
        self.assertEqual(self._login(ip="10.0.0.78").status_code, 200)

    def test_websocket_refused_without_session(self):
        msg = _run(_websocket_first_message("/ws/telemetry"))
        self.assertEqual(msg, {"type": "websocket.close", "code": 1008})

    def test_websocket_accepted_with_session(self):
        token = self._login().cookies.get(auth.COOKIE_NAME)
        msg = _run(_websocket_first_message("/ws/telemetry", f"{auth.COOKIE_NAME}={token}"))
        self.assertEqual(msg["type"], "websocket.accept")

    def test_auth_can_be_disabled_for_tests(self):
        os.environ["DASHBOARD_AUTH_ENABLED"] = "0"
        self.assertEqual(_run(_request("GET", "/api/stream/status")).status_code, 200)


if __name__ == "__main__":
    unittest.main()
