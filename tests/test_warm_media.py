import shutil
import unittest

from gpu_bridge.routing.warm import Router
from gpu_bridge.compute.warm_media import video
from gpu_bridge.routing.warm_report import assess


class Extra(unittest.TestCase):
    def test_video(self):
        self.assertIsNotNone(shutil.which("ffmpeg"))
        import subprocess as sp

        raw = bytes(range(256)) * 8
        clip = sp.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-s",
                "16x16",
                "-r",
                "2",
                "-i",
                "pipe:0",
                "-c:v",
                "ffv1",
                "-f",
                "matroska",
                "pipe:1",
            ],
            input=raw,
            timeout=5,
        )
        with Router() as r:
            scaled = video(r, clip, (16, 16, 8, 8), 2, 2)
            self.assertEqual(len(r.history), 2)
        decoded = sp.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                "pipe:0",
                "-pix_fmt",
                "rgba",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            input=scaled,
            timeout=5,
        )
        self.assertEqual(
            decoded,
            b"".join(
                raw[i : i + 4] for i in range(0, len(raw), 8) if (i // 64) % 2 == 0
            ),
        )

    def test_gates(self):
        self.assertFalse(assess([])["eligible"])
        sample = {
            "native_ns": 100,
            "total_ns": 60,
            "cpu_ns": 25,
            "baseline_cpu_ns": 50,
            "verified": True,
            "physical": True,
        }
        self.assertTrue(assess([sample] * 30)["eligible"])
        for key in ("verified", "physical", "native_ns", "baseline_cpu_ns"):
            self.assertFalse(
                assess([sample] * 29 + [dict(sample, **{key: False})])["eligible"]
            )
        self.assertFalse(assess([dict(sample, total_ns=120)] * 30)["eligible"])
