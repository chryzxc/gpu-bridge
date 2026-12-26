import time
import unittest
import zlib

from warm import Job, Policy, Router, discover, native, qualify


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

        class Engine:
            def __init__(self):
                events.append("open")

            def run(self, jobs):
                events.append(len(jobs))
                return list(map(native, jobs))

            def close(self):
                events.append("close")

        with Router(Engine, calibrate=True, idle=0.08) as r:
            first = [r.submit(Job("sum", b"\1"), source=s) for s in ("one", "two")]
            self.assertEqual([f.result(2) for f in first], [1, 1])
            self.assertEqual(r.submit(Job("sum", b"\1\1")).result(2), 2)
            time.sleep(0.2)
            self.assertEqual(events, ["open", 2, 1, "close"])
