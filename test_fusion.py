import unittest
from statistics import median
from time import perf_counter_ns

from resident import PoCL
from warm import Job, native, native_group
from warm_cl import Engine


class Fusion(unittest.TestCase):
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
        self.assertEqual(engine.run(jobs), expected)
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
            self.assertEqual(run(), expected, name)
        # Two full rotations put each path in each position twice.
        for i in range(2 * len(paths)):
            for n in range(len(paths)):
                name, run = paths[(i + n) % len(paths)]
                start = perf_counter_ns()
                result = run()
                timings[name].append(perf_counter_ns() - start)
                self.assertEqual(result, expected, name)
        for name, samples in timings.items():
            print("warm search ns", name, "median", median(samples), "samples", samples)

    def test_boundaries(self):
        engine = Engine(PoCL())
        self.addCleanup(engine.close)
        a = b"a" * 262145
        keys = tuple(b"a" * n for n in range(1, 17))
        jobs = [Job("search", a, keys=keys), Job("search", a, keys=(b"aa", b"a")),
                Job("search", a, keys=(b"x",)), Job("search", b"x", keys=(b"x",))]
        self.assertEqual(engine.run(jobs), [native(j) for j in jobs])
        self.assertEqual(engine.search.launches, 5)
        mixed = [jobs[-1], Job("sum", b"x"), jobs[-1]]
        self.assertEqual(engine.run(mixed), [[1], 120, [1]])
