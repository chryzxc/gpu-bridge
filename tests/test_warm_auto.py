import json
import subprocess
import sys
import unittest

from gpu_bridge.routing.warm import discover
from gpu_bridge.routing.warm_report import release_gate


class Automatic(unittest.TestCase):
    def test_infer(self):
        self.assertEqual(discover("auto", b"ab", keys=(b"a",)).op, "search")
        self.assertEqual(discover("auto", bytes(4), bytes(4)).op, "diff")
        self.assertEqual(discover("auto", bytes(4), dims=(1, 1, 1, 1)).op, "resize")
        with self.assertRaises(ValueError):
            discover("auto", b"ab")

    def test_pipe(self):
        p = subprocess.run(
            [sys.executable, "-B", "-m", "gpu_bridge.routing.warm_io"],
            input=b'{"op":"auto","data":"616161","keys":["6161"]}\n{}\n',
            capture_output=True,
            check=True,
            timeout=5,
        )
        self.assertEqual(
            list(map(json.loads, p.stdout.splitlines())),
            [{"result": [2]}, {"error": "invalid request"}],
        )

    def test_sessions(self):
        self.assertFalse(release_gate([]))
        rows = [
            {
                "native_ns": 100,
                "total_ns": 55,
                "baseline_cpu_ns": 80,
                "cpu_ns": 35,
                "verified": True,
                "physical": True,
                "order": i % 2,
            }
            for i in range(30)
        ]
        cases = [
            {"id": str(i), "safe": True, "cold": rows, "warm": rows} for i in range(3)
        ]
        self.assertTrue(release_gate(cases))
        self.assertFalse(release_gate([cases[0]] * 3))
        cases[1]["safe"] = False
        self.assertFalse(release_gate(cases))
