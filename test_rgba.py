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

    def test_reject_invalid_batch(self):
        from rgba import compare_batch

        ref = (2, 1, bytes(8))
        for batch in ([], [ref] * 33, [ref, (1, 2, bytes(8))],
                      [(2, 1, bytes(7))], [(2, 1, bytes(9))],
                      [(2, True, bytes(8))], [(2, 1, bytearray(8))]):
            with self.subTest(size=len(batch)), self.assertRaises(ValueError):
                compare_batch(ref, batch)
        for invalid in ((0, 0, b""), (-1, -1, bytes(4)), (2**64, 2, b"")):
            with self.assertRaises(ValueError):
                compare_batch(invalid, [invalid])
