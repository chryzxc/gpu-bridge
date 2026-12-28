import unittest
from gpu_bridge.devices import probe


class Contract(unittest.TestCase):
    def test_exact_roundtrip(self):
        probe.verify(b"abc", b"abc")

    def test_corruption(self):
        with self.assertRaises(ValueError):
            probe.verify(b"abc", b"abd")

    def test_never_admit_software_or_unknown(self):
        for name, free in [("software", 4096), ("unknown", None), ("unknown", 20), ("unknown", 4096)]:
            self.assertFalse(probe.allowed(name, free))
