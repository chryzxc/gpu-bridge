import unittest
from threading import Event
import zlib

from gpu_bridge.routing.warm import Job, Policy, Router, discover, native, qualify


class Tests(unittest.TestCase):
    def test_operations(self):
        a = bytes(range(16))
        self.assertEqual(native(Job("diff", a, bytes(4) + a[4:])), 1)
        self.assertEqual(native(Job("resize", a, dims=(2, 2, 1, 2))), a[:4] + a[8:12])
        self.assertEqual(native(Job("search", b"ababa", keys=(b"aba", b"b"))), [2, 2])
        self.assertEqual(native(Job("sum", a)), 120)
        self.assertEqual(zlib.decompress(native(Job("compress", a))), a)
        self.assertEqual(native(Job("decompress", zlib.compress(a))), a)
        self.assertEqual(discover("screenshot", a, a).op, "diff")
        self.assertEqual(discover("frame", a, dims=(2, 2, 1, 1)).op, "resize")
        with self.assertRaises(ValueError):
            discover("unknown", a)

    def test_diff_sparse_boundaries_and_partial_tail(self):
        a = bytes(4096 * 3 + 4)
        b = bytearray(a)
        b[4095] = 1
        b[4096:4100] = b"ABCD"
        b[-1] = 1
        self.assertEqual(native(Job("diff", a, bytes(b))), 3)

    def test_resize_matches_scalar_mixed_scaling_and_repeated_rows(self):
        data = bytes(range(60))
        for x, y in ((5, 8), (2, 7), (7, 2), (1, 1), (5, 1), (7, 3)):
            with self.subTest(x=x, y=y):
                expected = bytearray()
                for row in range(y):
                    for col in range(x):
                        pixel = row * 3 // y * 5 + col * 5 // x
                        expected.extend(data[4 * pixel : 4 * pixel + 4])
                result = native(Job("resize", data, dims=(5, 3, x, y)))
                self.assertIs(type(result), bytes)
                self.assertEqual(result, bytes(expected))

    def test_limits(self):
        for args in [
            ("diff", b"a", b"b"),
            ("sum", b""),
            ("search", b"x"),
            ("resize", bytes(4), b"", (), (1, 1, 1024, 1024)),
            ("sum", bytes(1048577)),
        ]:
            with self.assertRaises(ValueError):
                native(Job(*args))
        with self.assertRaises(ValueError):
            native(Job("decompress", zlib.compress(bytes(1048577))))

    def test_cpu_default(self):
        with Router() as r:
            self.assertEqual(r.submit(Job("sum", b"abc")).result(2), 294)
            self.assertEqual(r.history[-1]["route"], "cpu")
        with self.assertRaises(RuntimeError):
            r.submit(Job("sum", b"abc"))

    def test_learning(self):
        p = Policy()
        j = Job("sum", bytes(65536))
        self.assertFalse(p.use(j))
        for _ in range(3):
            p.record(j, 100, 50)
        self.assertTrue(p.use(j))
        self.assertFalse(p.use(Job("sum", bytes(1024))))
        p.record(j, 100, 130)
        self.assertFalse(p.use(j))
        self.assertFalse(qualify([]))

    def test_exploration_and_qualification_use_the_same_timing_rules(self):
        job = Job("sum", b"a")
        for invalid in (0, -1, True, 1.0):
            with self.subTest(invalid=invalid):
                p = Policy()
                self.assertFalse(p.explore(job, cpu_ns=invalid))
                for cpu, device in ((100, invalid), (invalid, 1)):
                    p = Policy()
                    p.record(job, cpu, device)
                    self.assertFalse(p.explore(job))
                    for _ in range(2):
                        p.record(job, 100, 20)
                    self.assertFalse(p.use(job, cpu_ns=100))
                p = Policy()
                for _ in range(3):
                    p.record(job, 100, 20)
                self.assertTrue(p.use(job))
                self.assertFalse(p.use(job, cpu_ns=invalid))
        p = Policy()
        self.assertTrue(p.explore(job, cpu_ns=1))  # No prior dispatch cost.
        p.record(job, 100, 40)
        self.assertFalse(p.explore(job, cpu_ns=50))
        self.assertTrue(p.explore(job, cpu_ns=51))
        for _ in range(2):
            p.record(job, 100, 20)
        self.assertTrue(p.use(job))
        self.assertFalse(p.use(job, cpu_ns=50))
        self.assertTrue(p.use(job, cpu_ns=51))
        self.assertFalse(p.explore(job, cpu_ns=50))
        p.record(job, 100, 80)
        self.assertFalse(p.use(job, cpu_ns=1000))  # A historical miss still blocks.

    def test_fault(self):
        class Wrong:
            def run(self, jobs):
                return [True] * len(jobs)

            def close(self):
                pass

        with Router(Wrong, calibrate=True) as r:
            self.assertEqual(r.submit(Job("sum", b"\1")).result(2), 1)
            self.assertTrue(r.failed)
            self.assertEqual(r.submit(Job("sum", b"\2")).result(2), 2)
            self.assertEqual(r.history[-1]["route"], "cpu")

    def test_reuse(self):
        events = []
        ready, released = Event(), Event()

        class QueuedRouter(Router):
            def _serve(self):
                ready.wait(2)
                super()._serve()

        class Engine:
            def __init__(self):
                events.append("open")

            def run(self, jobs):
                events.append(len(jobs))
                return list(map(native, jobs))

            def close(self):
                events.append("close")
                released.set()

        with QueuedRouter(Engine, calibrate=True, idle=0.25, batch_wait_ms=0) as r:
            # Distinct jobs exercise one grouped dispatch, not reference reuse.
            first = [r.submit(Job("sum", bytes([v])), source=str(v)) for v in (1, 2)]
            ready.set()
            self.assertEqual([f.result(2) for f in first], [1, 2])
            self.assertEqual(r.submit(Job("sum", b"\1\1")).result(2), 2)
            self.assertTrue(released.wait(2))
            self.assertEqual(events, ["open", 2, 1, "close"])
