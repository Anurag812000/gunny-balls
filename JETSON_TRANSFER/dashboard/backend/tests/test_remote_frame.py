"""Smaller snapshots on /api/frame.jpg for remote viewers (public link over a slow uplink)."""
import asyncio
import os
import tempfile
import unittest
from io import BytesIO
from unittest import mock

os.environ.setdefault("DASHBOARD_AUTH_ENABLED", "0")

import httpx

from app import main
from app.main import app


async def _get(path):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        return await c.get(path)


class RemoteFrameTests(unittest.TestCase):
    def setUp(self):
        fd, self.frame = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        self.original = b"\xff\xd8original-frame\xff\xd9"
        with open(self.frame, "wb") as f:
            f.write(self.original)
        self.env = mock.patch.dict(os.environ, {"GUNNY_FRAME_PATH": self.frame})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        os.unlink(self.frame)

    def test_plain_request_returns_frame_unchanged(self):
        with mock.patch.object(main, "_downscale_jpeg") as down:
            r = asyncio.run(_get("/api/frame.jpg"))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, self.original)
        self.assertEqual(r.headers["x-frame-scaled"], "0")
        down.assert_not_called()

    def test_width_request_returns_smaller_frame(self):
        with mock.patch.object(main, "_downscale_jpeg", return_value=b"small") as down:
            r = asyncio.run(_get("/api/frame.jpg?w=800&q=60"))
        self.assertEqual(r.content, b"small")
        self.assertEqual(r.headers["x-frame-scaled"], "1")
        down.assert_called_once_with(self.original, 800, 60)

    def test_width_and_quality_are_clamped(self):
        with mock.patch.object(main, "_downscale_jpeg", return_value=None) as down:
            asyncio.run(_get("/api/frame.jpg?w=5&q=500"))
        down.assert_called_once_with(self.original, 160, 90)

    def test_falls_back_to_original_without_image_library(self):
        with mock.patch.object(main, "_downscale_jpeg", return_value=None):
            r = asyncio.run(_get("/api/frame.jpg?w=800"))
        self.assertEqual(r.content, self.original)
        self.assertEqual(r.headers["x-frame-scaled"], "0")

    def test_stale_frame_is_not_served(self):
        os.utime(self.frame, (0, 0))
        r = asyncio.run(_get("/api/frame.jpg?w=800"))
        self.assertEqual(r.status_code, 404)


class DownscaleTests(unittest.TestCase):
    def test_downscale_with_pillow(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        buf = BytesIO()
        Image.new("RGB", (1224, 1024), (40, 120, 40)).save(buf, format="JPEG", quality=75)
        out = main._downscale_jpeg(buf.getvalue(), 800, 60)
        self.assertIsNotNone(out)
        self.assertEqual(Image.open(BytesIO(out)).size, (800, 669))

    def test_no_upscaling(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        buf = BytesIO()
        Image.new("RGB", (640, 480)).save(buf, format="JPEG")
        self.assertIsNone(main._downscale_jpeg(buf.getvalue(), 800, 60))


if __name__ == "__main__":
    unittest.main()
