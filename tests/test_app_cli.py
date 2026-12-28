import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gpu_bridge.routing.warm import MAX, Job, native


class Application(unittest.TestCase):
    def cli(self, *args, data=b"", code=0):
        p = subprocess.run(
            [sys.executable, "-B", "gpu-bridge", *args],
            input=data,
            check=False,
            capture_output=True,
            timeout=25,
        )
        self.assertEqual(p.returncode, code, p.stderr[:400])
        self.assertNotIn(b"Traceback", p.stderr)
        if code:
            self.assertFalse(p.stdout)
            return
        return json.loads(p.stdout)

    def test_doctor(self):
        info = self.cli("doctor")
        self.assertFalse(info["device_probe"])
        self.assertTrue(info["png"])
        self.assertTrue(info["ffmpeg"])

    def test_jobs(self):
        data = b'{"op":"sum","data":"0102"}\n{"op":"auto","data":"616161","keys":["6161"]}\n'
        for backend in ("native", "pocl"):
            args = (
                [] if backend == "native" else ["--backend", "pocl", "--approved-lab"]
            )
            row = self.cli("run", *args, data=data)
            self.assertEqual(row["results"], [3, [2]])
            self.assertEqual(row["route"], backend)
            self.assertGreater(row["elapsed_ns"], 0)
        self.assertEqual(
            self.cli("run", data=b'{"op":"resize","data":"00010203","dims":[1,1,2,1]}')[
                "results"
            ],
            [{"hex": "0001020300010203"}],
        )

    def test_reject(self):
        data = b'{"op":"sum","data":"01"}\n'
        for args in [
            ("run", "--backend", "gpu"),
            ("run", "--backend", "pocl"),
            ("run", "--backend", "gpu", "--approved-lab"),
            ("run", "--approved-lab", "--device", "invalid", "--backend", "gpu"),
        ]:
            self.cli(*args, data=data, code=2)
        for bad in (
            b"",
            data + b"{}",
            data * 65,
            b'{"op":"sum","data":"01","device":"invalid"}',
        ):
            self.cli("run", data=bad, code=2)

    def test_large_png(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            a, b = [str(Path(folder) / name) for name in ("a.png", "b.png")]
            im = Image.new("RGBA", (1920, 1080))
            im.save(a)
            im.putpixel((0, 0), (0, 0, 0, 1))
            im.putpixel((1919, 1079), (1, 0, 0, 0))
            im.save(b)
            row = self.cli("compare", a, b)
            self.assertEqual(row["different_pixels"], 2)
            self.assertEqual(row["pixels"], 1920 * 1080)
            self.assertEqual(row["route"], "native")
            self.assertEqual(self.cli("compare", a, a)["different_pixels"], 0)
            im.crop((0, 0, 1, 1)).save(b)
            self.cli("compare", a, b, code=2)

    def test_backend_truth(self):
        from unittest.mock import patch

        from gpu_bridge.api.application_cli import execute

        jobs = ((Job("sum", b"abc"),),)
        with patch("gpu_bridge.devices.warm_lab.run") as run:
            with self.assertRaises(ValueError):
                execute(jobs, "gpu", "0000:12:01.0", False)
            run.assert_not_called()
            for status, route in (("native", "native"), ("verified", "gpu")):
                run.return_value = ([[294]], status)
                self.assertEqual(
                    execute(jobs, "gpu", "0000:12:01.0", True), ([[294]], route)
                )
                self.assertEqual(run.call_args.kwargs["limits"].duration, 4)
        with patch("gpu_bridge.compute.candidate.isolated", return_value=[[0]]):
            self.assertEqual(execute(jobs, "pocl", None, True), ([[294]], "native"))

    def test_roundtrip(self):
        data = random.Random(10).randbytes(MAX)
        compressed = native(Job("compress", data))
        self.assertGreater(len(compressed), MAX)
        self.assertEqual(native(Job("decompress", compressed)), data)
