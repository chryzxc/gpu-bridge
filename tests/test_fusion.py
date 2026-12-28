import unittest
from statistics import median
from time import perf_counter_ns

from gpu_bridge.compute.resident import PoCL
from gpu_bridge.routing.warm import Job, exact, native, native_group
from gpu_bridge.compute.warm_cl import Engine


class Fusion(unittest.TestCase):
    def test_count_types_are_significant(self):
        for count in (False, 0.0):
            with self.subTest(count=count):
                self.assertFalse(exact([[count, 1]], [[0, 1]]))

    def assertBatchEqual(self, actual, expected, path):
        # Ordinary list equality treats False and 0.0 as integer zero.
        if not exact(actual, expected):
            self.fail(f"{path}: expected {expected!r}, got {actual!r}")

    def test_shared_search(self):
        data = b"ababaXYZ" * 30000
        jobs = [Job("search", data, keys=(k, b"aba"))
                for k in (b"ba", b"XYZ", b"not-found", b"aba")]
        engine = Engine(PoCL())
        self.addCleanup(engine.close)
        # Each block contains two overlapping aba matches, two ba and one
        # XYZ. No pattern crosses the block boundary. Neither CPU path is
        # the oracle for the other.
        expected = [[60000, 60000], [30000, 60000], [0, 60000], [60000, 60000]]
        self.assertBatchEqual(engine.run(jobs), expected, "cold fusion")
        self.assertEqual(engine.search.launches, 1)
        self.assertEqual(engine.search.transfers, 3)
        self.assertIsNone(engine.kernels)
        paths = (
            ("pocl_separate", lambda: [engine.one(j) for j in jobs]),
            ("pocl_fused", lambda: engine.run(jobs)),
            ("native_separate", lambda: [native(j) for j in jobs]),
            ("native_group", lambda: native_group(jobs)),
        )
        timings = {name: [] for name, _ in paths}
        for name, run in paths:
            self.assertBatchEqual(run(), expected, name)
        # Two full rotations put each path in each position twice.
        for i in range(2 * len(paths)):
            for n in range(len(paths)):
                name, run = paths[(i + n) % len(paths)]
                start = perf_counter_ns()
                result = run()
                timings[name].append(perf_counter_ns() - start)
                self.assertBatchEqual(result, expected, name)
        for name, samples in timings.items():
            print("warm search ns", name, "median", median(samples), "samples", samples)

    def test_boundaries(self):
        engine = Engine(PoCL())
        self.addCleanup(engine.close)
        a = b"a" * 262145
        keys = tuple(b"a" * n for n in range(1, 17))
        jobs = [Job("search", a, keys=keys), Job("search", a, keys=(b"aa", b"a")),
                Job("search", a, keys=(b"x",)), Job("search", b"x", keys=(b"x",))]
        self.assertBatchEqual(engine.run(jobs), [native(j) for j in jobs], "boundaries")
        self.assertEqual(engine.search.launches, 5)
        mixed = [jobs[-1], Job("sum", b"x"), jobs[-1]]
        self.assertBatchEqual(engine.run(mixed), [[1], 120, [1]], "mixed operations")
