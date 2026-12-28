import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from gpu_bridge.sessions.shared import Session, exchange
from gpu_bridge.routing.warm import Job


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
            patch("gpu_bridge.routing.warm.native", slow),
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

        from gpu_bridge.sessions.shared import handle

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

    def test_cancel_does_not_wait_on_dispatch_gate(self):
        from threading import Thread
        from time import monotonic

        from gpu_bridge.sessions.shared_worker import Worker

        worker = Worker("pocl", None, monotonic() + 2, early_exit, 1)
        cancel = Thread(target=worker.cancel, daemon=True)
        with worker.gate:
            cancel.start()
            cancel.join(1)
            self.assertFalse(cancel.is_alive())
            self.assertTrue(worker.cancelled.is_set())

    def test_recheck_after_waiting_for_gpu_allowance(self):
        from contextlib import contextmanager
        from threading import Event
        from unittest.mock import Mock, patch

        from gpu_bridge.sessions.shared_worker import Worker

        @contextmanager
        def observed_lock(lock, waiting):
            waiting.set()
            with lock:
                yield

        for reason in ("cancel", "stale", "deadline", "expired"):
            with (
                self.subTest(reason=reason),
                patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=1) as now,
            ):
                worker = Worker("gpu", None, 4, early_exit, 1)
                worker.pipe = Mock()
                worker.sample_at = 1
                budget = worker.budget
                assert budget is not None
                before = budget.remaining()
                lock, waiting = budget._lock, Event()
                with (
                    ThreadPoolExecutor(2) as pool,
                    patch.object(budget, "_lock", observed_lock(lock, waiting)),
                    lock,  # A status reader holds the allowance until we exit.
                ):
                    run = pool.submit(worker.run, [Job("sum", b"a")])
                    self.assertTrue(waiting.wait(1))
                    if reason == "cancel":
                        pool.submit(worker.cancel).result(1)
                    elif reason == "stale":
                        now.return_value = 1.75
                    else:
                        now.return_value = (
                            worker.deadline if reason == "deadline" else worker.end
                        )
                        worker.sample_at = now.return_value
                self.assertIsInstance(run.exception(), TimeoutError)
                worker.pipe.send.assert_not_called()
                self.assertEqual(budget.remaining(), before)
                self.assertEqual(worker.fault.is_set(), reason in ("stale", "deadline"))

    def test_cancel_during_blocked_gpu_send_keeps_charge(self):
        from threading import Event
        from unittest.mock import Mock, patch

        from gpu_bridge.sessions.shared_worker import Worker

        sending, release = Event(), Event()

        def blocked_send(jobs):
            sending.set()
            release.wait()
            raise BrokenPipeError()

        worker = Worker("gpu", None, 4, early_exit, 1)
        worker.pipe = Mock()
        worker.pipe.send.side_effect = blocked_send
        worker.sample_at = 1
        budget = worker.budget
        assert budget is not None
        before = budget.remaining()
        with (
            patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=1),
            ThreadPoolExecutor(2) as pool,
        ):
            run = pool.submit(worker.run, [Job("sum", b"a")])
            try:
                self.assertTrue(sending.wait(1))
                pool.submit(worker.cancel).result(1)
                self.assertTrue(worker.cancelled.is_set())
                charged = pool.submit(budget.remaining).result(1)
            finally:
                release.set()
            with self.assertRaises(BrokenPipeError):
                run.result()
        self.assertEqual(charged["bytes_left"], before["bytes_left"] - 1)
        self.assertEqual(charged["groups_left"], before["groups_left"] - 1)
        self.assertEqual(budget.remaining(), charged)

    def test_stale_at_send_blocks_before_budget_charge(self):
        from time import monotonic
        from unittest.mock import Mock

        from gpu_bridge.sessions.shared_worker import Worker

        worker = Worker("gpu", None, monotonic() + 2, early_exit, 1)
        worker.pipe = Mock()
        worker.sample_at = monotonic() - 1
        before = worker.budget.remaining()
        with self.assertRaises(TimeoutError):
            worker.run([Job("sum", b"a")])
        worker.pipe.send.assert_not_called()
        self.assertEqual(worker.budget.remaining(), before)
        self.assertTrue(worker.fault.is_set())

    def test_failed_send_still_charges_group(self):
        from time import monotonic
        from unittest.mock import Mock

        from gpu_bridge.sessions.shared_worker import Worker

        worker = Worker("gpu", None, monotonic() + 2, early_exit, 1)
        worker.pipe = Mock()
        worker.pipe.send.side_effect = BrokenPipeError
        worker.sample_at = monotonic()
        before = worker.budget.remaining()
        with self.assertRaises(BrokenPipeError):
            worker.run([Job("sum", b"a")])
        after = worker.budget.remaining()
        self.assertEqual(after["bytes_left"], before["bytes_left"] - 1)
        self.assertEqual(after["groups_left"], before["groups_left"] - 1)

    def test_newly_stale_sample_invalidates_reply(self):
        from time import monotonic
        from unittest.mock import Mock

        from gpu_bridge.sessions.shared_worker import Worker

        end = monotonic() + 2
        worker = Worker("gpu", None, end, early_exit, 1)
        worker.pipe = Mock()
        worker.pipe.poll.return_value = True
        worker.sample_at = monotonic()

        def reply():
            worker.sample_at = monotonic() - 1
            return [97], 0, 0

        worker.pipe.recv.side_effect = reply
        with self.assertRaises(TimeoutError):
            worker.run([Job("sum", b"a")])
        self.assertTrue(worker.fault.is_set())

    def test_cancel_during_receive_discards_reply(self):
        from time import monotonic
        from unittest.mock import Mock

        from gpu_bridge.sessions.shared_worker import Worker

        deadline = monotonic() + 2
        worker = Worker("pocl", None, deadline, early_exit, 1)
        worker.pipe = Mock()
        worker.pipe.poll.return_value = True

        def receive():
            worker.cancel()
            return "ready"

        worker.pipe.recv.side_effect = receive
        with self.assertRaises(TimeoutError):
            worker._receive(deadline)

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

        from gpu_bridge.devices.lab_guard import Sample

        slot = "0000:01:00.0"
        for temp, age in [(65, 0), (30, 1)]:
            with (
                patch("gpu_bridge.sessions.shared_worker.resolve") as resolve,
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

    def test_default_session_drains_ready_jobs_without_a_batch_delay(self):
        from unittest.mock import patch

        with Session() as s:
            self.assertEqual(s.router.batch_wait_ms, 0)
        with Session(batch_wait_ms=4) as s:
            self.assertEqual(s.router.batch_wait_ms, 4)
        for value in (-1, True, 0.5, 5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                with Session(batch_wait_ms=value):
                    pass
        # Zero wait must skip the speculative eligibility check as well.
        with Session() as s, patch.object(s.router, "_reason", wraps=s.router._reason) as reason:
            self.assertEqual(s.submit(Job("sum", b"a")).result(2), 97)
            self.assertEqual(reason.call_count, 1)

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
