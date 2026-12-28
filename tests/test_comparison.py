import random
import statistics
import time
import unittest

from gpu_bridge.compute.rgba import compare_batch


class Comparison(unittest.TestCase):
    def test_matches_independent_oracle(self):
        rng = random.Random(42)
        for w, h in [(3, 2), (257, 129), (256, 256)]:
            data = rng.randbytes(w * h * 4)
            for step in (1, 13, len(data)):
                changed = bytearray(data)
                for i in range(0, len(data), step):
                    changed[i] ^= 1
                changed[-1] ^= 2
                expected = len({i // 4 for i, (a, b) in enumerate(zip(data, changed)) if a != b})
                self.assertEqual(compare_batch((w, h, data), [(w, h, bytes(changed))]), [expected])

    def test_report_cost(self):
        data = random.Random(17).randbytes(256 * 256 * 4)
        ref = (256, 256, data)
        for kind, candidate, expected in [('sparse', data[:-1] + bytes([data[-1] ^ 1]), 1),
                                         ('dense', bytes(x ^ 1 for x in data), 256 * 256)]:
            batch = [(256, 256, candidate)] * 8
            timings = {'scalar': [], 'packed': []}
            for i in range(7):
                for route in (list(timings) if i % 2 else list(reversed(timings))):
                    start = time.perf_counter_ns()
                    if route == 'scalar':
                        actual = [sum(data[j:j+4] != buf[j:j+4] for j in range(0, len(data), 4))
                                  for _, _, buf in batch]
                    else:
                        actual = compare_batch(ref, batch)
                    timings[route].append((time.perf_counter_ns() - start) / 1e6)
                    self.assertEqual(actual, [expected] * 8)
            for route, samples in timings.items():
                print('BENCH', kind, route, 'median_ms', statistics.median(samples))
