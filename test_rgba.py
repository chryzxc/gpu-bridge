import unittest
from importlib import util


class BatchContract(unittest.TestCase):
    def test_counts_pixels_not_channels_in_input_order(self):
        self.assertIsNotNone(util.find_spec("rgba"), "RGBA reference is missing")
        from rgba import compare_batch

        transparent = bytes(4)
        reference = (2, 1, transparent * 2)
        candidates = [reference, (2, 1, bytes([255]) * 8),
                      (2, 1, transparent + bytes([1, 2, 3, 0])),
                      (2, 1, bytes([0, 0, 0, 1]) + transparent)]
        self.assertEqual(compare_batch(reference, candidates), [0, 2, 1, 1])
