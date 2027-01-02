"""Synthetic cancellation and deadline contracts, without a device or child."""

import json
import unittest
from concurrent.futures import Future, TimeoutError as FutureTimeout, wait
from threading import BoundedSemaphore, Event
from time import monotonic
from unittest.mock import Mock, patch

from gpu_bridge.sessions.shared import exchange, handle
from gpu_bridge.sessions.shared_worker import Worker
from gpu_bridge.routing.warm import MAX, Job, Router


class Boundaries(unittest.TestCase):
    def test_drained_cancellation_notifies_waiters_without_computing(self):
        ready = Event()

        class Paused(Router):
            def _serve(self):
                ready.wait(2)
                super()._serve()

        with Paused(batch_wait_ms=0) as router, patch("gpu_bridge.routing.warm.native", return_value=98) as work:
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
        with patch("gpu_bridge.sessions.shared.monotonic", side_effect=[10, 10.99]):
            handle(conn, session, slots)
        self.assertEqual(conn.settimeout.call_args.args, (1,))
        self.assertIn(b'"result"', conn.sendall.call_args.args[0])

    def test_client_connect_and_send_share_reply_deadline(self):
        with patch("gpu_bridge.sessions.shared.socket.socket") as create, patch(
            "gpu_bridge.sessions.shared.monotonic", side_effect=[10, 10, 20, 22.1]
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
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            sock.recv.return_value = b'{"hex":""}\n'
            self.assertEqual(exchange("queue", job), {"hex": ""})

    def test_status_rejects_impossible_gpu_allowance(self):
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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

    def test_status_hides_expired_samples_without_waiting_for_watchdog(self):
        from gpu_bridge.sessions.shared import Session

        worker = Worker("gpu", None, 4, None, 1)
        session = Mock(worker=worker, end=worker.end, open_ns=None)
        session.router.history = []
        session.router.failed = False
        worker.temp, worker.busy, worker.sample_at = 42.5, 0, 1

        def readings():
            row = Session.status(session)
            return row["temperature_c"], row["gpu_busy_pct"]

        clock = Mock(return_value=1.5)
        with patch("gpu_bridge.sessions.shared_worker.monotonic", clock), patch("gpu_bridge.sessions.shared.monotonic", clock):
            self.assertEqual(readings(), (42.5, 0))
            for at in (None, 0.99, 1.51):
                worker.sample_at = at
                self.assertEqual(readings(), (None, None))
            worker.sample_at = 1
            worker.deadline = 1.5
            self.assertEqual(readings(), (None, None))
            self.assertFalse(worker.fault.is_set())  # Status is observational.
            worker.deadline = worker.end
            session.router.failed = True
            self.assertEqual(readings(), (None, None))
            session.router.failed = False
            for flag in (worker.cancelled, worker.stopped, worker.fault):
                flag.set()
                self.assertEqual(readings(), (None, None))
                flag.clear()
            worker.deadline = worker.end + 1
            clock.return_value = worker.sample_at = worker.end - 0.001
            self.assertEqual(Session.status(session)["remaining_s"], 0)
            self.assertEqual(readings(), (42.5, 0))
            clock.return_value = worker.sample_at = worker.end
            self.assertEqual(readings(), (None, None))

    def test_status_rechecks_failure_after_observing_the_sample(self):
        from gpu_bridge.sessions.shared import Session

        for source in ("router", "worker"):
            with self.subTest(source=source):
                worker = Worker("gpu", None, 4, None, 1)
                session = Mock(worker=worker, end=worker.end, open_ns=None)
                session.router.history = []
                session.router.failed = False

                def sample():
                    # A mismatch can retire the router before worker shutdown.
                    if source == "router":
                        session.router.failed = True
                    else:
                        worker.fault.set()
                    return 41, 0

                with patch.object(worker, "telemetry", side_effect=sample):
                    row = Session.status(session)
                self.assertIs(row["failed"], True)
                self.assertIsNone(row["temperature_c"])
                self.assertIsNone(row["gpu_busy_pct"])

    def test_telemetry_drops_previous_busy_while_reading_next_counter(self):
        from gpu_bridge.devices.lab_guard import Sample

        worker = Worker("gpu", "fixture", 4, None, 1)
        worker.temp, worker.busy, worker.sample_at = 36, 77, 1
        binding = Mock()
        binding.sample.return_value = Sample("fixture", 1.25, 40, 4 << 30)
        observed = []

        def counter(path):
            # Observe the in-flight update without blocking on the state lock.
            acquired = worker._state.acquire(blocking=False)
            if acquired:
                worker._state.release()
                observed.append(worker.telemetry())
            return 12

        with (
            patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=1.25),
            patch.object(worker.stopped, "wait", side_effect=[False, True]),
            patch("gpu_bridge.sessions.shared_worker._counter", side_effect=counter),
        ):
            worker._monitor(Mock(), binding)
            self.assertEqual(observed, [(40, None)])
            self.assertEqual(worker.telemetry(), (40, 12))
            self.assertFalse(worker.fault.is_set())

        for missing in (OSError("unavailable"), ValueError("invalid"), -1, 101):
            worker.busy = 12
            with (
                self.subTest(missing=missing),
                patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=1.25),
                patch.object(worker.stopped, "wait", side_effect=[False, True]),
                patch("gpu_bridge.sessions.shared_worker._counter", side_effect=[missing]),
            ):
                worker._monitor(Mock(), binding)
                self.assertEqual(worker.telemetry(), (40, None))
                self.assertFalse(worker.fault.is_set())

    def test_status_checks_optional_sensor_fields_without_inferring_sample_age(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(**fields):
            row = {"backend": "gpu", "remaining_s": 0, **fields}
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        # Time is rounded for display; zero alone does not prove expiry.
        for busy in (0, 100, None):
            row = status(temperature_c=64.999, gpu_busy_pct=busy, failed=False)
            self.assertEqual(row["gpu_busy_pct"], busy)
        self.assertEqual(status(gpu_busy_pct=17)["gpu_busy_pct"], 17)
        self.assertIsNone(status(backend="native", temperature_c=None)["temperature_c"])
        self.assertIsNone(status(failed=True, gpu_busy_pct=None)["gpu_busy_pct"])
        # Zero is a wire boundary, not a reading emitted by the device provider.
        self.assertIsNone(status(last=None, temperature_c=0)["last"])
        for fields in (dict(last=[]), dict(failed=1), dict(failed=None), dict(temperature_c=True),
                       dict(temperature_c=-1), dict(temperature_c=65), dict(temperature_c="40"),
                       dict(gpu_busy_pct=-1), dict(gpu_busy_pct=101), dict(gpu_busy_pct=1.5),
                       dict(gpu_busy_pct=False), dict(backend="pocl", temperature_c=40),
                       dict(backend="native", gpu_busy_pct=0), dict(failed=True, temperature_c=40),
                       dict(gpu_busy_pct=0, temperature_c=None), dict(failed=True, gpu_busy_pct=1)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                status(**fields)

    def test_terminal_history_rules_out_live_readings_even_without_failed(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(**fields):
            row = {"backend": "gpu", "remaining_s": 1, **fields}
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        for history in (
            {"fallbacks": 1}, {"reasons": {"fallback": 1}}, {"reasons": {"fault": 1}},
            {"last": {"reason": "fault"}}, {"last": {"reason": "fallback"}},
            {"last": {"fallback": "ValueError"}},
        ):
            with self.subTest(history=history):
                self.assertEqual(status(**history)["backend"], "gpu")
                self.assertTrue(status(**history, failed=True)["failed"])
                for extra in ({"failed": False}, {"temperature_c": 40}, {"gpu_busy_pct": 0}):
                    with self.subTest(extra=extra), self.assertRaises(ValueError):
                        status(**history, **extra)

        # A stop is final but need not be a failure. Budget skips are not final.
        for history in ({"reasons": {"stopped": 1}}, {"last": {"reason": "stopped"}}):
            self.assertFalse(status(**history, failed=False)["failed"])
            with self.assertRaises(ValueError):
                status(**history, temperature_c=40)
        row = status(reasons={"budget": 1}, fallbacks=0, failed=False, gpu_busy_pct=0)
        self.assertEqual(row["gpu_busy_pct"], 0)

    def test_status_round_trip_checks_last_without_a_reason_histogram(self):
        from gpu_bridge.sessions.shared import Session
        from gpu_bridge.sessions.shared_protocol import checked_reply

        worker = Worker("pocl", None, 4, None, 1)
        session = Mock(worker=worker, end=worker.end, open_ns=0)
        session.router.failed = True
        session.router.batch_wait_ms = 0
        session.router.q.qsize.return_value = 0
        row = dict(op="sum", bytes=1, queue_ns=1, cpu_ns=2, total_ns=6, route="cpu")
        session.router.history = [dict(row, reason="fallback", fallback="ValueError")]

        def check(snapshot):
            return checked_reply(b'{"status":true}', json.dumps(snapshot).encode())

        with patch("gpu_bridge.sessions.shared.monotonic", return_value=3):
            first = Session.status(session)
            session.router.history.append(dict(row, reason="fault"))
            later = Session.status(session)
        self.assertEqual(check(first), first)
        self.assertEqual(check(later), later)
        self.assertEqual(later["fallbacks"], 1)
        self.assertEqual(later["last"]["reason"], "fault")
        # Without the histogram, only the last row proves the count is wrong.
        del first["reasons"]
        self.assertEqual(check(first), first)
        with self.assertRaises(ValueError):
            check(dict(first, fallbacks=0))

    def test_last_completion_must_fit_the_same_history_as_the_counts(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(**fields):
            row = dict(backend="gpu", remaining_s=1, failed=True,
                       temperature_c=None, gpu_busy_pct=None)
            row.update(fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        detail = {"fallback": "ValueError"}
        # The worker may fail without a completed job. An omitted last row
        # says nothing about counts; an explicit null means empty history.
        self.assertIsNone(status(completed=0, fallbacks=0, last=None)["last"])
        self.assertEqual(status(fallbacks=1)["fallbacks"], 1)
        self.assertEqual(status(last=detail, fallbacks=1)["last"], detail)
        self.assertEqual(status(last=detail, fallbacks=4)["last"], detail)
        self.assertEqual(status(last=detail, reasons={"fallback": 4})["last"], detail)
        self.assertEqual(status(last=detail, reasons={"fallback": 1})["last"], detail)
        self.assertEqual(status(last={"reason": "fault"}, completed=2, fallbacks=1,
                                reasons={"fallback": 1, "fault": 1})["completed"], 2)
        for fields in (
            dict(last=detail, fallbacks=0),
            dict(fallbacks=5),
            dict(reasons={"fallback": 5}),
            dict(last={"reason": "fallback"}, fallbacks=0),
            dict(last=detail, completed=0),
            dict(last=detail, p95_total_ns=None),
            dict(last=detail, reasons={"fault": 1}),
            dict(last={**detail, "reason": "stopped"}),
            dict(last={**detail, "route": "verified"}),
            dict(last=detail, operations={"compress": 1}),
            dict(last=detail, backend="native"),
            dict(last={"reason": "fault"}, reasons={"fallback": 1}),
            dict(last={"reason": "stopped"}, reasons={"fault": 1}),
            dict(last={"reason": "fault"}, completed=1, fallbacks=1),
            dict(last={"reason": "stopped"}, completed=1, verified=1),
            dict(last=None, completed=1),
            dict(last=None, fallbacks=1),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                status(**fields)

    def test_partial_last_reserves_one_compatible_operation_and_reason(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(last, **fields):
            row = dict(backend="gpu", remaining_s=1, last=last)
            row.update(fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        # Counts describe the whole window, not just the rows before last.
        mixed = dict(operations={"sum": 1, "compress": 1}, verified=1)
        self.assertEqual(status({"op": "compress"}, **mixed)["verified"], 1)
        self.assertEqual(status({"route": "verified"}, **mixed)["verified"], 1)
        # The first completion of a batch can be observed before its peers.
        cold = {"batch": 4, "cold": True, "device_ns": 0}
        self.assertEqual(status(cold, verified=1, completed=1)["last"], cold)
        self.assertEqual(status({"reason": "reused"}, fallbacks=1, completed=3)["fallbacks"], 1)
        self.assertEqual(status({"op": "sum", "reason": "native-only"},
                                backend="native")["backend"], "native")
        reasons = {"shortcut": 1, "calibration": 1}
        pair = dict(operations={"sum": 1, "diff": 1}, reasons=reasons)
        self.assertEqual(status({"op": "sum", "route": "verified"}, **pair)["reasons"], reasons)
        self.assertEqual(status({"op": "diff", "route": "cpu"}, **pair)["reasons"], reasons)
        for last, counts in (
            ({"op": "sum", "route": "cpu"}, mixed),
            ({"op": "diff", "route": "verified"}, pair),
            ({"op": "sum", "reason": "shortcut"}, pair),
            ({"reason": "calibration"}, dict(verified=0)),
            ({"route": "verified"}, dict(verified=0)),
            ({"cold": False}, dict(verified=0)),
            ({"batch": 1, "route": "cpu"}, {}),
            ({"device_ns": 0, "reason": "fallback"}, {}),
            ({"cold": True, "reason": "qualified"}, {}),
            ({"batch": 5}, {}), ({"batch": True}, {}),
            ({"cold": 0}, {}), ({"device_ns": -1}, {}),
            ({"reason": "qualified", "route": "cpu"}, {}),
            ({"reason": "reused"}, dict(completed=1, fallbacks=1)),
            ({"route": "cpu"}, dict(completed=1, verified=1)),
            ({"op": "compress", "fallback": "ValueError"}, {}),
            ({"op": "sum", "reason": "native-only"}, {}),
            ({"reason": "budget"}, dict(backend="pocl")),
            ({"route": "verified"}, dict(backend="native")),
            ({"reason": "fallback"}, dict(reasons={"fallback": 1, "fault": 1})),
            ({"reason": "qualified"}, dict(fallbacks=1, completed=2)),
            ({"reason": "fault"}, dict(reasons={"stopped": 1, "fault": 1})),
            ({"route": "other"}, {}), ({"op": []}, {}), ({"reason": None}, {}),
            ({"fallback": ""}, {}), ({"fallback": True}, {}),
        ):
            with self.subTest(last=last, counts=counts), self.assertRaises(ValueError):
                status(last, **counts)

    def test_cold_verifications_are_limited_to_the_first_dispatch(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(last, **counts):
            row = dict(backend="pocl", remaining_s=1, last=last, **counts)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        cold = {"cold": True, "batch": 2}
        # Other CPU completions may precede this batch. Its second result
        # need not be visible yet, even when its batch size is already known.
        for wins in (1, 2):
            self.assertEqual(status(cold, completed=3, verified=wins)["last"], cold)
        self.assertEqual(status({"cold": True}, verified=4)["verified"], 4)
        self.assertEqual(status({"cold": False}, completed=2, verified=2)["verified"], 2)
        # A full deque need not contain the first dispatch anymore.
        self.assertEqual(status({"cold": False}, completed=256, verified=1)["verified"], 1)
        for last, fields in (
            ({"cold": True, "batch": 1}, dict(completed=2, verified=2)),
            (cold, dict(reasons={"calibration": 3})),
            (cold, dict(reasons={"calibration": 1, "qualified": 1})),
            ({"cold": True}, dict(verified=5)),
            ({"cold": False}, dict(completed=1)),
            ({"cold": False}, dict(completed=3, verified=1)),
        ):
            with self.subTest(last=last, fields=fields), self.assertRaises(ValueError):
                status(last, **fields)

    def test_qualification_needs_warm_calibrations_before_the_first_win(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply
        from gpu_bridge.routing.warm import HISTORY_LIMIT, MIN_WARM_SAMPLES

        def status(**fields):
            row = dict(backend="pocl", remaining_s=1, **fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        # The cold dispatch is not a training sample. It can be another op.
        warm = MIN_WARM_SAMPLES
        first = warm + 2
        qualified = {"op": "sum", "reason": "qualified"}
        counts = {"calibration": warm + 1, "qualified": 1}
        ops = {"diff": 1, "sum": warm + 1}
        self.assertEqual(status(last=qualified, reasons=counts, operations=ops)["last"], qualified)
        self.assertEqual(status(last=qualified, completed=first)["completed"], first)
        self.assertEqual(status(reasons=counts)["reasons"], counts)
        # A truncated or unspecified window need not show the training rows.
        for fields in ({}, {"completed": HISTORY_LIMIT}):
            self.assertEqual(status(last=qualified, verified=1, **fields)["verified"], 1)
        self.assertEqual(status(reasons={"qualified": HISTORY_LIMIT})["reasons"]["qualified"],
                         HISTORY_LIMIT)
        for fields in (
            dict(last=qualified, completed=first - 1),
            dict(last=qualified, completed=first, verified=first - 1),
            dict(reasons={"calibration": warm, "qualified": 2}),
            dict(last={"reason": "calibration"}, reasons=counts),
            dict(last=qualified, operations={"diff": warm + 1, "sum": 1}),
            dict(reasons=counts, operations={"diff": 2, "sum": warm}),
            dict(reasons={**counts, "shortcut": 1}, operations={"diff": warm + 1, "sum": 2}),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                status(**fields)

    def test_every_qualified_operation_needs_its_own_training_rows(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(reasons, operations, **fields):
            row = dict(backend="pocl", remaining_s=1, reasons=reasons,
                       operations=operations, **fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        one = {"calibration": 4, "qualified": 2}
        two = {"calibration": 7, "qualified": 2}
        latest = {"reason": "qualified", "op": "sum"}
        # Two wins may share training, or have three samples apiece and a
        # common cold start. Reserve the known latest job only once.
        for fields in ({}, {"last": latest}):
            self.assertEqual(status(one, {"sum": 5, "diff": 1}, **fields)["reasons"], one)
            self.assertEqual(status(two, {"sum": 4, "diff": 4, "search": 1},
                                    **fields)["reasons"], two)
            with self.assertRaises(ValueError):
                status(one, {"sum": 4, "diff": 2}, **fields)
            with self.assertRaises(ValueError):
                status({**two, "calibration": 6}, {"sum": 4, "diff": 4}, **fields)

        # Only diff can support both qualifications with this training budget.
        mixed = {**one, "not-faster": 3}
        ops = {"sum": 4, "diff": 5}
        self.assertEqual(status(mixed, ops)["operations"], ops)
        with self.assertRaises(ValueError):
            status(mixed, ops, last=latest)
        # Shortcuts need non-sum jobs outside the training and winning rows.
        shortcut = {**two, "shortcut": 1}
        self.assertEqual(status(shortcut, {"sum": 1, "diff": 5, "search": 4},
                                last={"reason": "qualified", "op": "search"})["reasons"], shortcut)
        with self.assertRaises(ValueError):
            status(shortcut, {"sum": 2, "diff": 4, "search": 4})

    def test_reuse_after_fallback_needs_a_new_reference_in_a_later_group(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(**fields):
            row = dict(backend="gpu", remaining_s=1, last={"reason": "reused", "op": "sum"},
                       **fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        reasons = {"fallback": 1, "fault": 1, "reused": 1}
        self.assertEqual(status(reasons=reasons, operations={"sum": 2, "diff": 1})["reasons"], reasons)
        self.assertEqual(status(fallbacks=1)["fallbacks"], 1)
        # Without a fallback a pending candidate can seed reuse before it
        # completes, so a single visible reused row is possible.
        self.assertEqual(status(completed=1, fallbacks=0)["completed"], 1)
        for fields in (
            dict(completed=2, fallbacks=1),
            dict(completed=3, verified=1, fallbacks=1),
            dict(reasons={"fallback": 1, "reused": 2}),
            dict(reasons=reasons, operations={"sum": 1, "diff": 2}),
            dict(fallbacks=1, operations={"sum": 2, "compress": 1}),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                status(**fields)

    def test_status_timing_bounds_follow_the_known_completion_window(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(last, **fields):
            row = dict(backend="pocl", remaining_s=1, last=last, **fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        # All four timings use the same clock. Missing parts are unknown,
        # but the sum of the supplied parts still bounds the elapsed time.
        last = dict(queue_ns=2, cpu_ns=3, device_ns=4, total_ns=9)
        self.assertEqual(status(last, completed=1, p95_total_ns=9)["last"], last)
        self.assertEqual(status(dict(cpu_ns=0), p95_total_ns=0)["last"], {"cpu_ns": 0})
        for field in last:
            for bad in (None, True, -1, 0.5):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    status({**last, field: bad})
        with self.assertRaises(ValueError):
            status(dict(last, total_ns=8))
        with self.assertRaises(ValueError):
            status(dict(cpu_ns=3, total_ns=2))
        # With one completion p95 is that job, even if the only source of
        # the window size is an operation or reason histogram.
        for size in (dict(completed=1), dict(operations={"sum": 1}),
                     dict(reasons={"calibration": 1})):
            for p95 in (8, 10):
                with self.subTest(size=size, p95=p95), self.assertRaises(ValueError):
                    status(last, p95_total_ns=p95, **size)
        # The first completion can precede the other three published rows,
        # but all four CPU references have already run before dispatch.
        first = {"batch": 4, "cold": True, "queue_ns": 0}
        self.assertEqual(status(first, completed=1, p95_total_ns=4)["last"], first)
        with self.assertRaises(ValueError):
            status(first, completed=1, p95_total_ns=3)
        # At 19 completions nearest-rank p95 is the maximum; at 20 it is not.
        self.assertEqual(status(last, completed=19, p95_total_ns=10)["last"], last)
        for row in (last, dict(queue_ns=2, cpu_ns=3, device_ns=4)):
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    status(row, completed=19, p95_total_ns=8)
                self.assertEqual(status(row, completed=20, p95_total_ns=8)["last"], row)
                self.assertEqual(status(row, p95_total_ns=8)["last"], row)

    def test_zero_p95_limits_positive_completions_even_without_last(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(**fields):
            row = dict(backend="pocl", remaining_s=1, p95_total_ns=0, **fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        # At 20 rows one positive duration fits above p95. A latest win
        # already counted in the histogram must not consume a second slot.
        reasons = {"calibration": 1, "native-only": 19}
        latest = {"reason": "calibration", "cpu_ns": 1, "total_ns": 2}
        for fields in (dict(reasons=reasons), dict(reasons=reasons, last=latest),
                       dict(completed=20, fallbacks=1), dict(completed=40, verified=1, fallbacks=1),
                       dict(verified=12)):
            with self.subTest(fields=fields):
                self.assertEqual(status(**fields)["p95_total_ns"], 0)
        for fields in (
            dict(completed=1, verified=1), dict(completed=19, fallbacks=1),
            dict(reasons={"calibration": 1}), dict(operations={"sum": 1}, verified=1),
            dict(completed=39, verified=1, fallbacks=1), dict(verified=13),
            dict(reasons=reasons, last={"reason": "native-only", "queue_ns": 1}),
            dict(completed=20, last={"cold": False}),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                status(**fields)

    def test_qualification_implies_minimum_cpu_and_training_times(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(**fields):
            row = dict(backend="pocl", remaining_s=1, **fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        latest = {"reason": "qualified"}
        # A prior device time of one tick must beat 80% of the current CPU
        # time. The current dispatch itself need not repeat that performance.
        valid = dict(latest, cpu_ns=2, device_ns=4, total_ns=6)
        self.assertEqual(status(last=valid)["last"], valid)
        for last in (dict(latest, cpu_ns=1), dict(latest, total_ns=1),
                     dict(latest, queue_ns=1, device_ns=1, total_ns=3)):
            with self.subTest(last=last), self.assertRaises(ValueError):
                status(last=last)
        # Training needs positive device time and at least two CPU ticks.
        # With p95=2, three training rows fit above p95 only from 60 rows.
        self.assertEqual(status(last=latest, completed=60, p95_total_ns=2)["completed"], 60)
        with self.assertRaises(ValueError):
            status(last=latest, completed=59, p95_total_ns=2)
        with self.assertRaises(ValueError):
            status(last=valid, completed=60, p95_total_ns=2)
        with self.assertRaises(ValueError):
            status(reasons={"qualified": 1, "calibration": 4, "native-only": 55}, p95_total_ns=1)
        # Two trained operations require six separate completion rows over
        # two ticks, even if their observations shared some dispatches.
        for n, accepted in ((119, False), (120, True)):
            fields = dict(reasons={"calibration": 7, "qualified": 2, "native-only": n - 9},
                          operations={"sum": 4, "diff": 4, "search": 1, "compress": n - 9},
                          p95_total_ns=2)
            if accepted:
                self.assertEqual(status(**fields)["p95_total_ns"], 2)
            else:
                with self.assertRaises(ValueError):
                    status(**fields)
        # A rolled window can omit every training job, but each visible
        # qualification still has its own minimum CPU time.
        with self.assertRaises(ValueError):
            status(reasons={"qualified": 13, "native-only": 243}, p95_total_ns=1)

    def test_repeated_qualifications_need_room_above_two_nanoseconds(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply
        from gpu_bridge.routing.warm import HISTORY_LIMIT

        def status(size, **fields):
            row = dict(backend="pocl", remaining_s=1, p95_total_ns=2,
                       reasons={"calibration": 4, "qualified": 2, "native-only": size - 6},
                       **fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        # Three training rows plus at least the earlier win must exceed 2 ns.
        # The final win can take exactly 2 ns if its device duration is zero.
        latest = dict(op="sum", reason="qualified", cpu_ns=2, device_ns=0)
        for fields in ({}, {"last": latest}):
            with self.subTest(fields=fields):
                for size in (60, 79):
                    with self.assertRaises(ValueError):
                        status(size, **fields)
                self.assertEqual(status(80, **fields)["p95_total_ns"], 2)
        with self.assertRaises(ValueError):
            status(60, operations={"sum": 6, "compress": 54})
        # A last win taking more than 2 ns needs its own slot too. A peer
        # in the batch contributes CPU time even before its row is visible.
        for last in (dict(latest, device_ns=1), dict(latest, batch=2)):
            with self.subTest(last=last):
                with self.assertRaises(ValueError):
                    status(99, last=last)
                self.assertEqual(status(100, last=last)["last"], last)
        # A rolled window can include only the final wins of many buckets.
        rolled = dict(backend="pocl", remaining_s=1, p95_total_ns=2,
                      reasons={"qualified": 13, "native-only": HISTORY_LIMIT - 13})
        self.assertEqual(checked_reply(b'{"status":true}', json.dumps(rolled).encode()), rolled)

    def test_status_rejects_conflicting_history_and_cpu_savings_claims(self):
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
            with self.assertRaises(ValueError):
                exchange("queue", [{"stop": True}])
            create.assert_not_called()

    def test_job_replies_match_result_kind_and_search_count(self):
        searches = {"op": "auto", "data": "61", "keys": ["61", "61"], "other": " "}
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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

    def test_attempted_dispatch_requires_a_positive_cpu_reference(self):
        from gpu_bridge.sessions.shared_protocol import checked_reply

        def status(last, **fields):
            row = dict(backend="pocl", remaining_s=1, last=last, **fields)
            return checked_reply(b'{"status":true}', json.dumps(row).encode())

        def receipt(fields, cpu):
            row = dict(backend="pocl", op="sum", bytes=1, queue_ns=0, total_ns=2,
                       cpu_ns=cpu, **fields)
            return checked_reply(b'{"op":"sum","data":"01","receipt":true}',
                                 json.dumps(dict(result=1, receipt=row)).encode())

        skipped = dict(route="cpu", reason="not-faster")
        self.assertEqual(receipt(skipped, 0)["receipt"]["cpu_ns"], 0)
        self.assertEqual(status(dict(skipped, cpu_ns=0))["last"]["cpu_ns"], 0)
        for fields in (dict(route="verified", reason="calibration", batch=1, cold=True, device_ns=0),
                       dict(route="cpu", reason="fallback", fallback="ValueError")):
            with self.subTest(fields=fields):
                self.assertEqual(receipt(fields, 1)["receipt"]["cpu_ns"], 1)
                self.assertEqual(status(fields)["last"], fields)
                with self.assertRaises(ValueError):
                    receipt(fields, 0)
                with self.assertRaises(ValueError):
                    status(dict(fields, cpu_ns=0))
                with self.assertRaises(ValueError):
                    status(dict(fields, queue_ns=2, total_ns=2))
                with self.assertRaises(ValueError):
                    status(fields, completed=1, p95_total_ns=0)
        with self.assertRaises(ValueError):
            status({"cpu_ns": 0}, completed=1, verified=1)

    def test_receipt_matches_job_and_cannot_supply_client_measurements(self):
        job = {"op": "bytes", "data": "01", "receipt": True}
        base = dict(op="sum", bytes=1, route="verified", reason="calibration", backend="pocl",
                    queue_ns=2, cpu_ns=3, total_ns=10, batch=1, cold=True, device_ns=4)
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value

            def answer(**changes):
                reply = {"result": 1, "receipt": {**base, **changes}}
                sock.recv.return_value = json.dumps(reply).encode() + b"\n"
                return exchange("queue", job)["receipt"]

            self.assertEqual(answer()["route"], "verified")
            # Only the device component overflows at eight; nine fits exactly.
            self.assertEqual(answer(total_ns=9)["device_ns"], 4)
            # Two ticks of queue time may already cover two peers. A third
            # peer still needs one tick outside the reported stage sum.
            self.assertEqual(answer(batch=3, total_ns=9)["batch"], 3)
            self.assertEqual(answer(batch=4, total_ns=10)["batch"], 4)
            with self.assertRaises(ValueError):
                answer(batch=4, total_ns=9)
            with self.assertRaises(ValueError):
                answer(total_ns=8)
            for fields in (dict(op="diff"), dict(bytes=True), dict(bytes=2), dict(backend="native"),
                           dict(reason="fallback"), dict(client_ns=0), dict(batch=0), dict(batch=[]),
                           dict(cold=1),
                           dict(route="cpu"), dict(total_ns=4), dict(device_ns=-1)):
                with self.subTest(fields=fields), self.assertRaises(ValueError):
                    answer(**fields)

    def test_matching_cpu_receipts_cover_budget_and_fallback(self):
        job = {"op": "sum", "data": "02", "receipt": True}
        base = dict(op="sum", bytes=1, route="cpu", backend="gpu", queue_ns=2, cpu_ns=3, total_ns=5)
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            for job, good, bad in cases:
                with self.subTest(job=job):
                    sock.recv.return_value = json.dumps(good).encode() + b"\n"
                    self.assertEqual(exchange("queue", job), good)
                    sock.recv.return_value = json.dumps(bad).encode() + b"\n"
                    with self.assertRaises(ValueError):
                        exchange("queue", job)

    def test_receipts_cannot_claim_dispatch_for_a_shortcut(self):
        base = dict(bytes=1, backend="gpu", queue_ns=0, cpu_ns=2, total_ns=3)
        verified = dict(route="verified", reason="calibration", batch=1, cold=True, device_ns=1)
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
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
            with self.assertRaises(ValueError):
                answer("sum", **warm, cpu_ns=1)

    def test_receipt_accounts_for_resize_output_and_minimum_peer_bytes(self):
        job = {"op": "resize", "data": "01020304", "dims": [1, 1, 2, 1], "receipt": True}
        base = dict(op="resize", bytes=4, backend="gpu", queue_ns=0, cpu_ns=1, total_ns=3)
        verified = dict(route="verified", reason="calibration", batch=1, cold=True, device_ns=1)
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value

            def answer(**fields):
                reply = {"hex": job["data"] * 2, "receipt": {**base, **fields}}
                sock.recv.return_value = json.dumps(reply).encode() + b"\n"
                return exchange("queue", job)["receipt"]

            # Scale down only the client's allowance check, not job validation.
            with patch("gpu_bridge.sessions.shared_protocol.MAX", 12):
                self.assertEqual(answer(**verified)["route"], "verified")
                with self.assertRaises(ValueError):
                    answer(**dict(verified, batch=2))
            with patch("gpu_bridge.sessions.shared_protocol.MAX", 11):
                self.assertEqual(answer(route="cpu", reason="budget")["route"], "cpu")
                self.assertEqual(answer(**dict(verified, backend="pocl"))["route"], "verified")
                with self.assertRaises(ValueError):
                    answer(**verified)
                with self.assertRaises(ValueError):
                    answer(route="cpu", reason="fallback", fallback="TimeoutError")

    def test_excessive_reply_nesting_is_a_protocol_error(self):
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
            sock = create.return_value.__enter__.return_value
            sock.recv.return_value = b'{"result":' + b'[' * 2000 + b']' * 2000 + b'}\n'
            with self.assertRaises(ValueError):
                exchange("queue", {"op": "sum", "data": "61"})

    def test_client_does_not_send_nonstandard_numbers(self):
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
            with self.assertRaises(ValueError):
                exchange("queue", {"data": float("inf")})
            create.assert_not_called()

    def test_oversized_frame_does_not_open_a_connection(self):
        with patch("gpu_bridge.sessions.shared.socket.socket") as create:
            with self.assertRaises(ValueError):
                exchange("queue", {"data": "a" * (4 * MAX + 4096)})
            create.assert_not_called()

    def test_worker_start_rechecks_memory_and_stop_after_process_setup(self):
        from gpu_bridge.devices.lab_guard import Sample

        slot = "0000:01:00.0"
        for change, error in (("memory", PermissionError), ("cancel", TimeoutError),
                              ("timeout", TimeoutError), ("loss", OSError)):
            with (
                self.subTest(change=change),
                patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=1) as clock,
                patch("gpu_bridge.sessions.shared_worker.resolve") as resolve,
                patch("gpu_bridge.sessions.shared_worker.mp.get_context") as context,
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
        from gpu_bridge.devices.lab_guard import Sample

        for delay in ("lookup", "construction"):
            with (
                self.subTest(delay=delay),
                patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=1) as clock,
                patch("gpu_bridge.sessions.shared_worker.resolve") as resolve,
                patch("gpu_bridge.sessions.shared_worker.mp.get_context") as context,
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
        from gpu_bridge.devices.lab_guard import Guard, Limits, Sample
        from gpu_bridge.sessions.shared_worker import _start_child

        target = Mock()
        slot = ("0000:01:00.0", 1234)
        limits = Limits(slot[0], 65, .5, 8 << 20, 2 << 30, 4)
        guard = Guard(limits, opted_in=True)
        sample = Sample(slot[0], 1.5, 40, 4 << 30)
        guard.start(sample, 1.5, limits.budget)
        guard.check(sample, 1.5, before_start=True)
        with patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=2) as clock:
            for now, end, snapshot in ((2, 2, guard), (2.01, 3, guard), (2, 3, None)):
                with self.subTest(now=now, end=end, snapshot=snapshot):
                    pipe = Mock()
                    clock.return_value = now
                    _start_child(target, pipe, "gpu", slot, end, snapshot)
                    target.assert_not_called()
                    pipe.close.assert_called_once()
            early = Mock()
            early.poll.return_value = True
            early.recv_bytes.return_value = b"G"
            _start_child(target, early, "gpu", slot, 3, guard)
            target.assert_called_once_with(early, "gpu", slot)

    def test_worker_construction_failure_closes_both_pipes(self):
        with (
            patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=1),
            patch("gpu_bridge.sessions.shared_worker.mp.get_context") as context,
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
            patch("gpu_bridge.sessions.shared_worker.monotonic", return_value=worker.sample_at),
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
