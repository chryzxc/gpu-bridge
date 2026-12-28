import importlib.util
import unittest


class BenchmarkInputs(unittest.TestCase):
    def test_reproducible_distinct_frames_with_known_counts(self):
        self.assertIsNotNone(importlib.util.find_spec('gpu_bridge.bench.benchmark_inputs'),
                             'benchmark frame generator is missing')
        from gpu_bridge.bench.benchmark_inputs import frames
        reference = bytes(range(64))
        iterator = frames(reference, 4, 4, 4, seed=17)
        self.assertIs(iter(iterator), iterator)
        first = list(iterator)
        self.assertEqual(first, list(frames(reference, 4, 4, 4, seed=17)))
        self.assertEqual(len({image[2] for image, _ in first}), 4)
        for image, expected in first:
            self.assertEqual(image[:2], (4, 4))
            actual = sum(reference[i:i+4] != image[2][i:i+4]
                         for i in range(0, len(reference), 4))
            self.assertEqual(actual, expected)
            self.assertGreater(expected, 0)
