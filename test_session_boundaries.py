"""Synthetic cancellation and deadline contracts, without a device or child."""

import json
import unittest
from concurrent.futures import Future, TimeoutError as FutureTimeout, wait
from threading import BoundedSemaphore, Event
from time import monotonic
from unittest.mock import Mock, patch

from shared import exchange, handle
from shared_worker import Worker
from warm import MAX, Job, Router


class Boundaries(unittest.TestCase):
    def test_drained_cancellation_notifies_waiters_without_computing(self):
        ready = Event()

        class Paused(Router):
            def _serve(self):
                ready.wait(2)
                super()._serve()

        with Paused(batch_wait_ms=0) as router, patch("warm.native", return_value=98) as work:
            dropped = router.submit(Job("sum", b"a"))
            self.assertTrue(dropped.cancel())
            kept = router.submit(Job("sum", b"b"))
            ready.set()
            self.assertEqual(kept.result(2), 98)
            self.assertEqual(wait([dropped, kept], timeout=0).not_done, set())
            work.assert_called_once_with(Job("sum", b"b"))
            self.assertEqual(len(router.history), 1)

    def test_future_timeout_cancels_queued_or_stops_running_work(self):
        for running in (False, True):
            with self.subTest(running=running):
                session, future = Mock(), Future()
                if running:
                    future.set_running_or_notify_cancel()
                session.submit.return_value = future
                conn = self.connection()
                slots = BoundedSemaphore(1)
                slots.acquire()
                with patch.object(future, "result", side_effect=FutureTimeout):
                    handle(conn, session, slots)
                self.assertTrue(slots.acquire(False))
                self.assertEqual(session.cancel.called, running)
                self.assertEqual(future.cancelled(), not running)
                self.assertIn(b"error", conn.sendall.call_args.args[0])

    def connection(self):
        conn = Mock()
        conn.__enter__ = Mock(return_value=conn)
        conn.__exit__ = Mock(return_value=False)
        conn.gettimeout.return_value = 1
        conn.recv.return_value = b'{"op":"sum","data":"61"}\n'
        return conn

    def test_one_read_cannot_turn_two_lines_into_a_stop_command(self):
        for chunks in (
            [b'\n{"stop":true}\n'],
            [b'{"stop":', b'\ntrue}\n'],
            [b'{"stop":true}\n\n'],
            [b'{"stop":\n', b'true}\n'],
        ):
            with self.subTest(chunks=chunks):
                session, conn = Mock(), self.connection()
                conn.recv.side_effect = chunks
                slots = BoundedSemaphore(1)
                slots.acquire()
                handle(conn, session, slots)
                session.cancel.assert_not_called()
                session.submit.assert_not_called()
                self.assertIn(b'"error"', conn.sendall.call_args.args[0])
                self.assertTrue(slots.acquire(False))

    def test_single_line_stop_can_span_reads(self):
        session, conn = Mock(), self.connection()
        conn.recv.side_effect = [b'{"st', b'op":true}', b'\n']
        slots = BoundedSemaphore(1)
        slots.acquire()
        handle(conn, session, slots)
        session.cancel.assert_called_once_with()
        self.assertIn(b'"stopping": true', conn.sendall.call_args.args[0])
        self.assertTrue(slots.acquire(False))

    def test_response_does_not_inherit_last_read_timeout(self):
        conn = self.connection()
        slots = BoundedSemaphore(1)
        slots.acquire()
        session = Mock()
        session.submit.return_value.result.return_value = 97
        with patch("shared.monotonic", side_effect=[10, 10.99]):
            handle(conn, session, slots)
        self.assertEqual(conn.settimeout.call_args.args, (1,))
        self.assertIn(b'"result"', conn.sendall.call_args.args[0])

    def test_client_connect_and_send_share_reply_deadline(self):
        with patch("shared.socket.socket") as create, patch(
            "shared.monotonic", side_effect=[10, 10, 20, 22.1]
        ):
            sock = create.return_value.__enter__.return_value
            with self.assertRaises(TimeoutError):
                exchange("queue", {"status": True})
            self.assertEqual(sock.settimeout.call_args.args, (2,))
            sock.recv.assert_not_called()

    def test_client_rejects_ambiguous_replies_before_attaching_timing(self):
        invalid = (
            b'{"result":1,"result":2}\n',
            (b'{"result":1,"receipt":{"route":"verified","r\\u006fute":"cpu","op":"sum",'
             b'"bytes":1,"backend":"native","reason":"native-only","queue_ns":0,"cpu_ns":1,"total_ns":1}}\n'),
            b'{"result":NaN}\n',
            b'[]\n',
            '{"result":1}\n'.encode("utf-16-be"),
            b'\xef\xbb\xbf{"result":1}\n',
        )
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            for frame in invalid:
                sock.recv.return_value = frame
                with self.subTest(frame=frame), self.assertRaises(ValueError):
                    exchange("queue", {"op": "sum", "data": "01", "receipt": b'"receipt"' in frame})
            sock.recv.return_value = (
                b'{"result":1,"receipt":{"route":"cpu","op":"sum","bytes":1,"backend":"native",'
                b'"reason":"native-only","queue_ns":0,"cpu_ns":1,"total_ns":1}}\n'
            )
            reply = exchange("queue", {"op": "sum", "data": "01", "receipt": True})
            self.assertEqual(reply["result"], 1)
            self.assertEqual(reply["receipt"]["route"], "cpu")
            self.assertGreaterEqual(reply["receipt"]["client_ns"], 0)

    def test_control_replies_must_match_the_request(self):
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            for command, frames in (
                ("stop", (b'{}', b'{"stopping":1}', b'{"stopping":false}',
                          b'{"stopping":true,"result":0}', b'{"stopping":true}\n')),
                ("status", (b'{"stopping":true}', b'{"backend":"native"}',
                            b'{"backend":"native","remaining_s":true}',
                            b'{"backend":"native","remaining_s":-1}',
                            b'{"backend":"gpu","remaining_s":5}',
                            b'{"backend":"native","remaining_s":1,"last":{"total_ns":1e999}}',
                            b'{"backend":"other","remaining_s":1}',
                            b'{"backend":"native","remaining_s":1,"stopping":true}')),
            ):
                for frame in frames:
                    with self.subTest(command=command, frame=frame), self.assertRaises(ValueError):
                        sock.recv.return_value = frame + b"\n"
                        exchange("queue", {command: True})
                sock.recv.return_value = b'{"error":"busy"}\n'
                self.assertEqual(exchange("queue", {command: True}), {"error": "busy"})
            sock.recv.return_value = b'{"stopping":true}\n'
            self.assertIs(exchange("queue", {"stop": True})["stopping"], True)
            sock.recv.return_value = b'{"backend":"native","remaining_s":0.5,"completed":4}\n'
            self.assertEqual(exchange("queue", {"status": True})["completed"], 4)

    def test_empty_decompression_reply_is_valid(self):
        import zlib

        job = {"op": "decompress", "data": zlib.compress(b"").hex()}
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            sock.recv.return_value = b'{"hex":""}\n'
            self.assertEqual(exchange("queue", job), {"hex": ""})

    def test_status_rejects_impossible_gpu_allowance(self):
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value

            def status(budget, backend="gpu"):
                row = dict(backend=backend, remaining_s=1, gpu_budget=budget)
                sock.recv.return_value = json.dumps(row).encode() + b"\n"
                return exchange("queue", {"status": True})["gpu_budget"]

            for size, groups in ((MAX, 16), (MAX - 1, 15), (0, 15), (MAX - 16, 0)):
                budget = dict(bytes_left=size, groups_left=groups)
                self.assertEqual(status(budget), budget)
            for size, groups in ((MAX + 1, 16), (MAX, 17), (MAX - 1, 16), (MAX, 15),
                                 (MAX - 1, 14), (True, 1), (1, False), (-1, 1), (1, -1)):
                with self.subTest(size=size, groups=groups), self.assertRaises(ValueError):
                    status(dict(bytes_left=size, groups_left=groups))
            for budget in (None, [], {"bytes_left": 0}, {"groups_left": 0},
                           dict(bytes_left=0, groups_left=0, extra=0)):
                with self.subTest(budget=budget), self.assertRaises(ValueError):
                    status(budget)
            for backend in ("native", "pocl"):
                self.assertIsNone(status(None, backend))
                with self.assertRaises(ValueError):
                    status(dict(bytes_left=MAX, groups_left=16), backend)

    def test_status_rejects_conflicting_history_and_cpu_savings_claims(self):
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value

            def status(**fields):
                row = {"backend": "pocl", "remaining_s": 1, **fields}
                sock.recv.return_value = json.dumps(row).encode() + b"\n"
                return exchange("queue", {"status": True})

            counts = dict(completed=2, verified=1, fallbacks=1, cpu_saved_ns=None,
                          reasons={"calibration": 1, "fallback": 1}, operations={"sum": 2})
            self.assertEqual(status(**counts)["completed"], 2)
            self.assertEqual(status(completed=0, reasons={}, operations={})["completed"], 0)
            # A debit can precede the first completion. Counters use history only.
            empty = status(backend="gpu", completed=0, verified=0, fallbacks=0,
                           p95_total_ns=None, gpu_budget=dict(bytes_left=MAX - 1, groups_left=15))
            self.assertEqual(empty["completed"], 0)
            native = status(backend="native", completed=2, operations={"sum": 2},
                            reasons={"reused": 1, "native-only": 1}, p95_total_ns=0)
            self.assertEqual(native["completed"], 2)
            mixed = status(operations={"diff": 1, "compress": 1},
                           reasons={"shortcut": 1, "native-only": 1})
            self.assertEqual(mixed["reasons"]["shortcut"], 1)
            for fields in (dict(completed=True), dict(completed=257), dict(verified=True),
                           dict(fallbacks=-1), dict(cpu_saved_ns=0), dict(cpu_saved_ns=999),
                           dict(completed=1, verified=1, fallbacks=1),
                           dict(backend="native", completed=1, verified=1),
                           dict(backend="native", completed=1, fallbacks=1),
                           dict(completed=1, operations={"sum": True}),
                           dict(completed=1, reasons={"fallback": 2}),
                           dict(completed=1, reasons={"qualified": 1}, verified=0),
                           dict(completed=1, reasons={"fallback": 1}, fallbacks=0),
                           dict(completed=1, verified=1, operations={"compress": 1}),
                           dict(completed=1, operations={"sum": 2}), dict(reasons=[]),
                           dict(completed=0, p95_total_ns=0), dict(completed=1, p95_total_ns=None),
                           dict(completed=1, p95_total_ns=True), dict(reasons={"unknown": 1}),
                           dict(reasons={"budget": 1}), dict(operations={"unknown": 1}),
                           dict(operations={"sum": 0}), dict(operations={"sum": 257}),
                           dict(operations={"sum": 2}, reasons={"calibration": 1}),
                           dict(operations={"sum": 1}, reasons={"shortcut": 1}),
                           dict(verified=1, p95_total_ns=None),
                           dict(operations={"sum": 1}, reasons={"native-only": 1}),
                           dict(operations={"compress": 1}, reasons={"not-faster": 1}),
                           dict(backend="native", reasons={"shortcut": 1})):
                with self.subTest(fields=fields), self.assertRaises(ValueError):
                    status(**fields)

    def test_job_envelope_distinguishes_errors_controls_and_receipts(self):
        job = {"op": "sum", "data": "01"}
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            for frame in (b'{}', b'{"stopping":true}', b'{"result":1,"hex":"01"}',
                          b'{"result":true}', b'{"result":[false]}', b'{"hex":"xz"}',
                          b'{"result":-1}', b'{"result":[]}', b'{"error":null}',
                          b'{"error":"busy","result":1}', b'{"result":1,"receipt":{}}'):
                with self.subTest(frame=frame), self.assertRaises(ValueError):
                    sock.recv.return_value = frame + b"\n"
                    exchange("queue", job)
            sock.recv.return_value = b'{"result":1}\n'
            self.assertEqual(exchange("queue", job), {"result": 1})
            with self.assertRaises(ValueError):
                exchange("queue", {**job, "receipt": True})
            sock.recv.return_value = b'{"result":1,"receipt":true}\n'
            with self.assertRaises(ValueError):
                exchange("queue", {**job, "receipt": True})
            sock.recv.return_value = b'{"hex":"01020304"}\n'
            resize = {"op": "resize", "data": "01020304", "dims": [1, 1, 1, 1]}
            self.assertEqual(exchange("queue", resize), {"hex": "01020304"})

    def test_client_does_not_send_non_object_requests(self):
        with patch("shared.socket.socket") as create:
            with self.assertRaises(ValueError):
                exchange("queue", [{"stop": True}])
            create.assert_not_called()

    def test_job_replies_match_result_kind_and_search_count(self):
        searches = {"op": "auto", "data": "61", "keys": ["61", "61"], "other": " "}
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            sock.recv.return_value = b'{"result":[1,1]}\n'
            self.assertEqual(exchange("queue", searches), {"result": [1, 1]})
            for request, frame in (
                (searches, b'{"result":[1]}'),
                (searches, b'{"result":1}'),
                ({"op": "bytes", "data": "01"}, b'{"hex":"01"}'),
                ({"op": "text", "data": "61", "keys": ["61"]}, b'{"result":1}'),
                ({"op": "compress", "data": "01"}, b'{"result":1}'),
                ({"op": "frame", "data": "01020304", "dims": [1, 1, 1, 1]}, b'{"hex":"123"}'),
                ({"op": "resize", "data": "01020304", "dims": [1, 1, 1, 1]}, b'{"hex":"01"}'),
                ({"op": "compress", "data": "01"}, b'{"hex":"xz"}'),
            ):
                with self.subTest(request=request, frame=frame), self.assertRaises(ValueError):
                    sock.recv.return_value = frame + b"\n"
                    exchange("queue", request)

    def test_reply_bounds_follow_the_request_sent_not_a_later_mutation(self):
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            job = {"op": "auto", "data": "61", "keys": ["61"]}
            sock.sendall.side_effect = lambda _: job["keys"].append("61")
            sock.recv.return_value = b'{"result":[1]}\n'
            self.assertEqual(exchange("queue", job), {"result": [1]})
            sock.sendall.side_effect = None
            for request, frame in (
                ({"op": "bytes", "data": "01"}, b'{"result":256}'),
                ({"op": "screenshot", "data": "01020304", "other": "00000000"}, b'{"result":2}'),
                ({"op": "text", "data": "61", "keys": ["6161"]}, b'{"result":[1]}'),
                ({"op": "text", "data": "61", "keys": ["61"]}, b'{"result":[true]}'),
                ({"op": "compress", "data": "01"}, b'{"hex":"00  00"}'),
                ({"op": "compress", "data": "01"}, b'{"hex":""}'),
                ({"op": "bad"}, b'{"result":0}'),
                ({"status": 1}, b'{"backend":"native","remaining_s":1}'),
                ({"stop": 1}, b'{"stopping":true}'),
            ):
                with self.subTest(request=request, frame=frame), self.assertRaises(ValueError):
                    sock.recv.return_value = frame + b"\n"
                    exchange("queue", request)
            sock.recv.return_value = b'{"error":"busy"}\n'
            self.assertEqual(exchange("queue", {"op": "bad"}), {"error": "busy"})

    def test_receipt_matches_job_and_cannot_supply_client_measurements(self):
        job = {"op": "bytes", "data": "01", "receipt": True}
        base = dict(op="sum", bytes=1, route="verified", reason="calibration", backend="pocl",
                    queue_ns=2, cpu_ns=3, total_ns=10, batch=1, cold=True, device_ns=4)
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value

            def answer(**changes):
                reply = {"result": 1, "receipt": {**base, **changes}}
                sock.recv.return_value = json.dumps(reply).encode() + b"\n"
                return exchange("queue", job)["receipt"]

            self.assertEqual(answer()["route"], "verified")
            # Only the device component overflows at eight; nine fits exactly.
            self.assertEqual(answer(total_ns=9)["device_ns"], 4)
            with self.assertRaises(ValueError):
                answer(total_ns=8)
            for fields in (dict(op="diff"), dict(bytes=True), dict(bytes=2), dict(backend="native"),
                           dict(reason="fallback"), dict(client_ns=0), dict(batch=0), dict(cold=1),
                           dict(route="cpu"), dict(total_ns=4), dict(device_ns=-1)):
                with self.subTest(fields=fields), self.assertRaises(ValueError):
                    answer(**fields)

    def test_matching_cpu_receipts_cover_budget_and_fallback(self):
        job = {"op": "sum", "data": "02", "receipt": True}
        base = dict(op="sum", bytes=1, route="cpu", backend="gpu", queue_ns=2, cpu_ns=3, total_ns=5)
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            for extra in (dict(reason="budget"), dict(reason="fallback", fallback="TimeoutError")):
                row = {**base, **extra}
                sock.recv.return_value = json.dumps({"result": 2, "receipt": row}).encode() + b"\n"
                reply = exchange("queue", job)
                self.assertEqual(reply["receipt"]["reason"], extra["reason"])
                self.assertEqual(reply["result"], 2)

    def test_known_results_cannot_contradict_wire_inputs(self):
        pixel = "01020304"
        cases = (
            ({"op": "auto", "data": "6161", "keys": ["61", "6161", "61"]},
             {"result": [2, 1, 2]}, {"result": [2, 1, 1]}),
            ({"op": "frame", "data": pixel, "dims": [1, 1, 1, 1]},
             {"hex": pixel}, {"hex": "01020305"}),
            ({"op": "diff", "data": pixel, "other": pixel},
             {"result": 0}, {"result": 1}),
            ({"op": "screenshot", "data": pixel, "other": "01020305"},
             {"result": 1}, {"result": 0}),
        )
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            for job, good, bad in cases:
                with self.subTest(job=job):
                    sock.recv.return_value = json.dumps(good).encode() + b"\n"
                    self.assertEqual(exchange("queue", job), good)
                    sock.recv.return_value = json.dumps(bad).encode() + b"\n"
                    with self.assertRaises(ValueError):
                        exchange("queue", job)

    def test_receipts_cannot_claim_dispatch_for_a_shortcut(self):
        base = dict(bytes=1, backend="gpu", queue_ns=0, cpu_ns=1, total_ns=3)
        verified = dict(route="verified", reason="calibration", batch=1, cold=True, device_ns=1)
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value

            def answer(op, **fields):
                job = {"op": op, "data": "01", "receipt": True}
                reply = {"result": 1, "receipt": dict(base, op=op, **fields)}
                if op == "search":
                    job["keys"] = ["0102"]
                    reply["result"] = [0]
                sock.recv.return_value = json.dumps(reply).encode() + b"\n"
                return exchange("queue", job)["receipt"]

            for reason in ("shortcut", "budget", "reused", "fault", "stopped"):
                self.assertEqual(answer("search", route="cpu", reason=reason)["reason"], reason)
            for fields in (verified, dict(route="cpu", reason="not-faster"),
                           dict(route="cpu", reason="fallback", fallback="TimeoutError")):
                with self.subTest(fields=fields), self.assertRaises(ValueError):
                    answer("search", **fields)
            with self.assertRaises(ValueError):
                answer("sum", route="cpu", reason="shortcut")
            with self.assertRaises(ValueError):
                answer("sum", **dict(verified, reason="qualified"))
            warm = dict(verified, reason="qualified", cold=False)
            self.assertEqual(answer("sum", **warm)["reason"], "qualified")

    def test_receipt_accounts_for_resize_output_and_minimum_peer_bytes(self):
        job = {"op": "resize", "data": "01020304", "dims": [1, 1, 2, 1], "receipt": True}
        base = dict(op="resize", bytes=4, backend="gpu", queue_ns=0, cpu_ns=1, total_ns=3)
        verified = dict(route="verified", reason="calibration", batch=1, cold=True, device_ns=1)
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value

            def answer(**fields):
                reply = {"hex": job["data"] * 2, "receipt": {**base, **fields}}
                sock.recv.return_value = json.dumps(reply).encode() + b"\n"
                return exchange("queue", job)["receipt"]

            # Scale down only the client's allowance check, not job validation.
            with patch("shared_protocol.MAX", 12):
                self.assertEqual(answer(**verified)["route"], "verified")
                with self.assertRaises(ValueError):
                    answer(**dict(verified, batch=2))
            with patch("shared_protocol.MAX", 11):
                self.assertEqual(answer(route="cpu", reason="budget")["route"], "cpu")
                self.assertEqual(answer(**dict(verified, backend="pocl"))["route"], "verified")
                with self.assertRaises(ValueError):
                    answer(**verified)
                with self.assertRaises(ValueError):
                    answer(route="cpu", reason="fallback", fallback="TimeoutError")

    def test_excessive_reply_nesting_is_a_protocol_error(self):
        with patch("shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            sock.recv.return_value = b'{"result":' + b'[' * 2000 + b']' * 2000 + b'}\n'
            with self.assertRaises(ValueError):
                exchange("queue", {"op": "sum", "data": "61"})

    def test_client_does_not_send_nonstandard_numbers(self):
        with patch("shared.socket.socket") as create:
            with self.assertRaises(ValueError):
                exchange("queue", {"data": float("inf")})
            create.assert_not_called()

    def test_oversized_frame_does_not_open_a_connection(self):
        with patch("shared.socket.socket") as create:
            with self.assertRaises(ValueError):
                exchange("queue", {"data": "a" * (4 * MAX + 4096)})
            create.assert_not_called()

    def test_worker_start_rechecks_memory_and_stop_after_process_setup(self):
        from lab_guard import Sample

        slot = "0000:01:00.0"
        for change, error in (("memory", PermissionError), ("cancel", TimeoutError),
                              ("timeout", TimeoutError), ("loss", OSError)):
            with (
                self.subTest(change=change),
                patch("shared_worker.monotonic", return_value=1) as clock,
                patch("shared_worker.resolve") as resolve,
                patch("shared_worker.mp.get_context") as context,
            ):
                worker = Worker("gpu", slot, 4, None, .25)
                before = worker.budget.remaining()
                ctx = context.return_value
                ctx.Pipe.return_value = (Mock(), Mock())
                proc = ctx.Process.return_value
                proc.pid = None
                capacity = (2 << 30) + (8 << 20)

                def sample():
                    free = capacity
                    if ctx.Process.called:
                        if change == "memory":
                            free -= 1
                        elif change == "cancel":
                            worker.cancel()
                        elif change == "timeout":
                            clock.return_value = 1.25
                        else:
                            raise OSError("lost telemetry")
                    return Sample(slot, clock.return_value, 40, free)

                resolve.return_value.sample.side_effect = sample
                with self.assertRaises(error):
                    worker.start()
                ctx.Process.assert_called_once()
                proc.start.assert_not_called()
                self.assertEqual(worker.starts, 0)
                self.assertEqual(worker.budget.remaining(), before)
                self.assertEqual(worker.fault.is_set(), change != "cancel")
                for pipe in ctx.Pipe.return_value:
                    pipe.close.assert_called_once()

    def test_startup_budget_includes_lookup_and_pipe_construction(self):
        from lab_guard import Sample

        for delay in ("lookup", "construction"):
            with (
                self.subTest(delay=delay),
                patch("shared_worker.monotonic", return_value=1) as clock,
                patch("shared_worker.resolve") as resolve,
                patch("shared_worker.mp.get_context") as context,
            ):
                slot = "0000:01:00.0"
                worker = Worker("gpu", slot, 4, None, .25)
                ctx = context.return_value
                ctx.Pipe.return_value = (Mock(), Mock())
                ctx.Process.return_value.pid = None
                binding = Mock()
                binding.sample.return_value = Sample(slot, 1, 40, 4 << 30)

                def lookup(address):
                    if delay == "lookup":
                        clock.return_value = 1.25
                    return binding

                def construct(**kwargs):
                    clock.return_value = 1.25
                    return ctx.Process.return_value

                resolve.side_effect = lookup
                ctx.Process.side_effect = construct
                with self.assertRaises(TimeoutError):
                    worker.start()
                ctx.Process.return_value.start.assert_not_called()
                if delay == "lookup":
                    binding.sample.assert_not_called()
                    ctx.Pipe.assert_not_called()
                else:
                    ctx.Process.assert_called_once()
                    for pipe in ctx.Pipe.return_value:
                        pipe.close.assert_called_once()

    def test_delayed_shared_child_skips_backend_at_startup_deadline(self):
        from lab_guard import Guard, Limits, Sample
        from shared_worker import _start_child

        target = Mock()
        slot = ("0000:01:00.0", 1234)
        limits = Limits(slot[0], 65, .5, 8 << 20, 2 << 30, 4)
        guard = Guard(limits, opted_in=True)
        sample = Sample(slot[0], 1.5, 40, 4 << 30)
        guard.start(sample, 1.5, limits.budget)
        guard.check(sample, 1.5, before_start=True)
        with patch("shared_worker.monotonic", return_value=2) as clock:
            for now, end, snapshot in ((2, 2, guard), (2.01, 3, guard), (2, 3, None)):
                with self.subTest(now=now, end=end, snapshot=snapshot):
                    pipe = Mock()
                    clock.return_value = now
                    _start_child(target, pipe, "gpu", slot, end, snapshot)
                    target.assert_not_called()
                    pipe.close.assert_called_once()
            early = Mock()
            _start_child(target, early, "gpu", slot, 3, guard)
            target.assert_called_once_with(early, "gpu", slot)

    def test_worker_construction_failure_closes_both_pipes(self):
        with (
            patch("shared_worker.monotonic", return_value=1),
            patch("shared_worker.mp.get_context") as context,
        ):
            worker = Worker("pocl", None, 4, None, 1)
            ctx = context.return_value
            ctx.Pipe.return_value = (Mock(), Mock())
            ctx.Process.side_effect = OSError("child setup")
            with self.assertRaisesRegex(OSError, "child setup"):
                worker.start()
            self.assertTrue(worker.fault.is_set())
            for pipe in ctx.Pipe.return_value:
                pipe.close.assert_called_once()

    def worker(self):
        worker = Worker("gpu", None, monotonic() + 4, None, 2)
        worker.process = Mock(pid=1)
        worker.pipe = Mock()
        worker.sample_at = monotonic()
        return worker

    def test_known_child_exit_blocks_debit_and_send(self):
        worker = self.worker()
        worker.process.is_alive.return_value = False
        before = worker.budget.remaining()
        with self.assertRaises(RuntimeError):
            worker.run([Job("sum", b"a")])
        self.assertEqual(worker.budget.remaining(), before)
        self.assertTrue(worker.fault.is_set())
        worker.pipe.send.assert_not_called()

    def test_child_exit_at_commit_blocks_debit_and_send(self):
        worker = self.worker()
        worker.process.is_alive.return_value = True
        before = worker.budget.remaining()
        charge = worker.budget.charge

        def exit_at_charge(jobs, **kwargs):
            # All preflight checks see a live worker, however many there are.
            worker.process.is_alive.return_value = False
            return charge(jobs, **kwargs)

        with (
            patch("shared_worker.monotonic", return_value=worker.sample_at),
            patch.object(worker.budget, "charge", side_effect=exit_at_charge) as debit,
        ):
            with self.assertRaisesRegex(RuntimeError, "worker exited"):
                worker.run([Job("sum", b"a")])
        debit.assert_called_once()
        self.assertEqual(worker.budget.remaining(), before)
        self.assertTrue(worker.fault.is_set())
        worker.pipe.send.assert_not_called()

    def test_child_exit_seen_with_reply_discards_value_without_refund(self):
        worker = self.worker()
        worker.process.is_alive.return_value = True

        def reply():
            worker.process.is_alive.return_value = False
            return [97], 0, 0

        worker.pipe.recv.side_effect = reply
        with self.assertRaises(RuntimeError):
            worker.run([Job("sum", b"a")])
        self.assertEqual(worker.budget.remaining()["groups_left"], 15)
        self.assertTrue(worker.fault.is_set())
