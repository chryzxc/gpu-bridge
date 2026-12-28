"""Wire compatibility, attribution and redaction with synthetic requests."""

import json
import socket
import subprocess
import sys
import unittest
from threading import BoundedSemaphore

from gpu_bridge.sessions.shared import Session, handle, receive
from gpu_bridge.routing.warm import Job, Router


def request(session, line):
    left, right = socket.socketpair()
    with right:
        right.settimeout(2)
        right.sendall(line + b"\n")
        slots = BoundedSemaphore(1)
        slots.acquire()
        handle(left, session, slots)
        return json.loads(receive(right))


class Receipts(unittest.TestCase):
    def test_cli(self):
        with subprocess.Popen(
            [sys.executable, "gpu-bridge", "session", "--seconds", "10", "--batch-wait-ms", "1"],
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            assert proc.stdout is not None
            path = json.loads(proc.stdout.readline())["socket"]

            def send(*args, data=b""):
                return json.loads(subprocess.check_output(
                    [sys.executable, "gpu-bridge", "send", path, *args],
                    input=data, timeout=4,
                ))

            try:
                self.assertEqual(send("status")["batch_wait_ms"], 1)
                self.assertEqual(send("logs", "aa", data=b"aaa"), {"result": [2]})
                reply = send("logs", "aa", "--receipt", data=b"aaa")
                self.assertEqual(reply["result"], [2])
                self.assertEqual(reply["receipt"]["op"], "search")
                self.assertEqual(reply["receipt"]["backend"], "native")
                self.assertEqual(reply["receipt"]["route"], "cpu")
                self.assertEqual(reply["receipt"]["reason"], "native-only")
                receipt = reply["receipt"]
                self.assertGreaterEqual(receipt["client_encode_ns"], 0)
                self.assertGreaterEqual(receipt["client_decode_ns"], 0)
                self.assertGreaterEqual(
                    receipt["client_ns"],
                    receipt["total_ns"]
                    + receipt["client_encode_ns"]
                    + receipt["client_decode_ns"],
                )
            finally:
                send("stop")
                proc.wait(timeout=4)

    def test_binary_and_no_input_echo(self):
        line = (b'{"op":"resize","data":"01020304","dims":[1,1,1,1],'
                b'"source":"private-label","receipt":true}')
        with Session() as s:
            reply = request(s, line)
            self.assertEqual(reply["hex"], "01020304")
            rec = reply["receipt"]
            self.assertEqual(rec["op"], "resize")
            self.assertGreaterEqual(rec["total_ns"], rec["queue_ns"] + rec["cpu_ns"])
            self.assertEqual(set(rec), {"backend", "op", "bytes", "cpu_ns", "queue_ns",
                                        "total_ns", "route", "reason"})
            self.assertNotIn("private-label", str(s.status()))
            self.assertIsNone(s.status()["gpu_budget"])

    def test_receipts_do_not_follow_global_last(self):
        with Router() as router:
            a = router.submit(Job("sum", b"a"))
            b = router.submit(Job("diff", bytes(4), bytes(4)))
            self.assertEqual(b.result(2), 0)
            self.assertEqual(a.result(2), 97)
            self.assertEqual(a.receipt["op"], "sum")
            self.assertEqual(b.receipt["op"], "diff")
            a.receipt["op"] = "changed"
            self.assertEqual(router.history[0]["op"], "sum")

    def test_late_candidate_does_not_train_or_claim_verification(self):
        from threading import Event

        stop = Event()

        class Late:
            def run(self, jobs):
                stop.set()
                return [97]

            def close(self):
                pass

        with Router(Late, calibrate=True, cancelled=stop) as router:
            future = router.submit(Job("sum", b"a"))
            self.assertEqual(future.result(2), 97)
            self.assertEqual(future.receipt["route"], "cpu")
            self.assertEqual(future.receipt["reason"], "stopped")
            self.assertFalse(router.policy.times)

    def test_idle_worker_fault_does_not_attempt_offload(self):
        from unittest.mock import patch

        with (
            Session("pocl", approved=True) as session,
            patch.object(session.worker, "start", side_effect=AssertionError) as start,
        ):
            session.worker.fault.set()
            self.assertTrue(session.status()["failed"])
            reply = request(session, b'{"op":"sum","data":"61","receipt":true}')
            self.assertEqual(reply["result"], 97)
            self.assertEqual(reply["receipt"]["reason"], "fault")
            self.assertEqual(reply["receipt"]["route"], "cpu")
            self.assertEqual(session.status()["fallbacks"], 0)
            start.assert_not_called()

    def test_fault_during_batch_cannot_train_or_verify(self):
        from threading import Event

        fault = Event()

        class Faulting:
            def run(self, jobs):
                fault.set()
                return [97]

            def close(self):
                pass

        with Router(Faulting, calibrate=True, fault=fault) as router:
            first = router.submit(Job("sum", b"a"))
            self.assertEqual(first.result(2), 97)
            self.assertEqual(first.receipt["reason"], "fallback")
            self.assertEqual(first.receipt["route"], "cpu")
            self.assertFalse(router.policy.times)
            second = router.submit(Job("sum", b"a"))
            self.assertEqual(second.result(2), 97)
            self.assertEqual(second.receipt["reason"], "fault")

    def test_bad_candidate_returns_native_receipt(self):
        class Incorrect:
            def run(self, jobs):
                return [0]

            def close(self):
                pass

        with Router(Incorrect, calibrate=True) as router:
            future = router.submit(Job("sum", b"a"))
            self.assertEqual(future.result(2), 97)
            self.assertEqual(future.receipt["route"], "cpu")
            self.assertEqual(future.receipt["reason"], "fallback")
            self.assertTrue(router.failed)

    def test_malformed_control_or_receipt_never_runs_work(self):
        with Session() as s:
            for line in (
                b'{"op":"sum","data":"01","receipt":1}',
                b'{"op":"sum","data":"01","receipt":false,"receipt":true}',
                b'{"stop":1}', b'{"status":1}', b'{"stop":false,"stop":true}',
                b'{"stop":true,"receipt":true}',
            ):
                self.assertIn("error", request(s, line))
            self.assertFalse(s.stop.is_set())
            self.assertEqual(s.status()["completed"], 0)
