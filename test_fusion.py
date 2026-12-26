import unittest
from statistics import median
from time import perf_counter_ns

from resident import PoCL
from warm import Job, native
from warm_cl import Engine


class Fusion(unittest.TestCase):
    def test_shared_search(self):
        data = b"ababaXYZ" * 30000
        jobs = [Job("search", data, keys=(k, b"aba"))
                for k in (b"ba", b"XYZ", b"not-found", b"aba")]
        engine = Engine(PoCL())
        self.addCleanup(engine.close)
        expected = [native(j) for j in jobs]
        self.assertEqual(engine.run(jobs), expected)
        self.assertEqual(engine.search.launches, 1)
        self.assertEqual(engine.search.transfers, 3)
        self.assertIsNone(engine.kernels)
        timings = [[], [], []]
        paths = (lambda: [engine.one(j) for j in jobs], lambda: engine.run(jobs),
                 lambda: [native(j) for j in jobs])
        for i in range(9):
            for n in range(3):
                k = (i + n) % 3
                start = perf_counter_ns()
                result = paths[k]()
                timings[k].append(perf_counter_ns() - start)
                self.assertEqual(result, expected)
        print("PoCL warm separate/fused/native ns", list(map(median, timings)), timings)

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
