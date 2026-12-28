import unittest

from gpu_bridge.compute.resident import PoCL
from gpu_bridge.routing.warm import Job, Router, native
from gpu_bridge.compute.warm_cl import Engine


class Kernels(unittest.TestCase):
    def test_cross_submission(self):
        device = PoCL()
        with Router(lambda: Engine(device), calibrate=True, idle=1) as r:
            a = bytes(range(256)) * 256
            jobs = [
                Job("diff", a, bytes(len(a))),
                Job("resize", a, dims=(128, 128, 37, 59)),
                Job("sum", a),
                Job("search", b"ababa", keys=(b"aba", b"ba")),
            ]
            for j in jobs:
                self.assertEqual(r.submit(j).result(20), native(j))
            self.assertFalse(r.failed)
            self.assertEqual(
                [x["cold"] for x in r.history], [True, False, False, False]
            )
            self.assertEqual(
                r.submit(Job("compress", a)).result(2), native(Job("compress", a))
            )
            self.assertEqual(r.history[-1]["route"], "cpu")
