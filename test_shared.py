import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from shared import Session, exchange
from warm import Job


def stalled(pipe, backend, slot):
    sleep(30)


def early_exit(pipe, backend, slot):
    pipe.close()


class Shared(unittest.TestCase):
    def test_child_exit(self):
        with Session("pocl", approved=True, seconds=10, target=early_exit) as s:
            self.assertEqual(s.submit(Job("sum", b"a")).result(3), 97)
            self.assertTrue(s.status()["failed"])

    def test_stop_before_launch(self):
        from threading import Event
        from unittest.mock import patch

        started, release = Event(), Event()

        def slow(job):
            started.set()
            release.wait(2)
            return 97

        with (
            patch("warm.native", slow),
            Session("pocl", approved=True, seconds=10, target=early_exit) as s,
        ):
            first = s.submit(Job("sum", b"a"))
            self.assertTrue(started.wait(1))
            second = s.submit(Job("sum", b"a"))
            s.cancel()
            release.set()
            self.assertEqual([first.result(2), second.result(2)], [97, 97])
            self.assertEqual(s.worker.starts, 0)

    def test_handler_timeout(self):
        import socket
        from concurrent.futures import Future
        from threading import Semaphore
        from unittest.mock import Mock

        from shared import handle

        future = Future()
        future.result = Mock(side_effect=TimeoutError)
        session = Mock()
        session.submit.return_value = future
        left, right = socket.socketpair()
        with right:
            right.sendall(b'{"op":"sum","data":"61"}\n')
            handle(left, session, Semaphore())
            self.assertIn(b"error", right.recv(128))
        self.assertTrue(future.cancelled())

    def test_clients(self):
        with subprocess.Popen(
            [sys.executable, "gpu-bridge", "session", "--seconds", "10"],
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            assert proc.stdout is not None
            path = json.loads(proc.stdout.readline())["socket"]
            try:
                self.assertEqual(os.stat(os.path.dirname(path)).st_mode & 0o777, 0o700)
                self.assertIn("error", exchange(path, {"op": "bad"}))
                with ThreadPoolExecutor(4) as pool:
                    replies = list(
                        pool.map(
                            lambda i: exchange(
                                path, {"op": "bytes", "data": "01", "source": str(i)}
                            ),
                            range(4),
                        )
                    )
                self.assertEqual([x["result"] for x in replies], [1] * 4)
                for adapter, data, args, expected in [
                    ("logs", b"aaaa", ["aa"], [3]),
                    ("rgba", b"abcdabcd", [], 0),
                ]:
                    out = subprocess.check_output(
                        [sys.executable, "gpu-bridge", "send", path, adapter, *args],
                        input=data,
                        timeout=5,
                    )
                    self.assertEqual(json.loads(out)["result"], expected)
                status = exchange(path, {"status": True})
                self.assertEqual(status["completed"], 6)
                self.assertIsNone(status["cpu_saved_ns"])
                self.assertNotIn("abcd", str(status))
            finally:
                exchange(path, {"stop": True})
                proc.wait(timeout=5)
            self.assertFalse(os.path.exists(path))
            self.assertEqual(proc.returncode, 0)

    def test_pocl(self):
        with Session("pocl", approved=True, seconds=12) as s:
            j = Job("search", b"ababa", keys=(b"aba",))
            for job, expected in [
                (j, [2]),
                (Job("search", j.data, keys=(b"b",)), [2]),
                (Job("sum", b"ab"), 195),
            ]:
                self.assertEqual(s.submit(job).result(10), expected)
            stats = s.status()
            self.assertEqual(stats["verified"], 3, stats)
            self.assertEqual(stats["uploads"], 1)
            self.assertEqual(stats["starts"], 1)
            self.assertEqual(stats["backend"], "pocl")
            self.assertIsNone(stats["gpu_busy_pct"])

    def test_fault(self):
        with Session(
            "pocl", approved=True, seconds=3, target=stalled, timeout=0.2
        ) as s:
            for n in (1, 2):
                self.assertEqual(s.submit(Job("sum", bytes([n]))).result(2), n)
            self.assertTrue(s.status()["failed"])
            self.assertEqual(s.status()["starts"], 1)
            self.assertFalse(s.worker.process.is_alive())

    def test_hot_or_stale(self):
        from time import monotonic
        from unittest.mock import patch

        from lab_guard import Sample

        slot = "0000:01:00.0"
        for temp, age in [(65, 0), (30, 1)]:
            with (
                patch("shared_worker.resolve") as resolve,
                Session(
                    "gpu", approved=True, device=slot, seconds=3, target=stalled
                ) as s,
            ):
                resolve.return_value.sample.return_value = Sample(
                    slot, monotonic() - age, temp, 4 << 30
                )
                self.assertEqual(s.submit(Job("sum", b"a")).result(2), 97)
                self.assertTrue(s.status()["failed"])
                self.assertEqual(s.status()["starts"], 0)

    def test_idle_and_policy(self):
        with Session("pocl", approved=True, seconds=12) as s:
            j = Job("sum", b"a")
            for _ in range(3):
                self.assertEqual(s.submit(j).result(10), 97)
                sleep(0.12)
            self.assertEqual(s.status()["starts"], 1)
            self.assertEqual(s.status()["verified"], 2)
            self.assertEqual(s.status()["last"]["reason"], "not-faster")
            self.assertFalse(s.status()["failed"])

    def test_denied(self):
        for args in [
            {"backend": "gpu"},
            {
                "backend": "gpu",
                "approved": True,
                "seconds": 10,
                "device": "0000:01:00.0",
            },
            {"backend": "pocl"},
            {"backend": "native", "device": "x"},
        ]:
            with self.assertRaises((ValueError, PermissionError)):
                Session(**args)
