"""Synthetic admission cases. Never open a device or start a child."""

import unittest
from time import perf_counter_ns
from unittest.mock import patch

from gpu_bridge.sessions.shared import Session
from gpu_bridge.sessions.shared_worker import GPUAllowance
from gpu_bridge.routing.warm import MAX, Job, JobFuture, Router, native


class Admission(unittest.TestCase):
    def test_oversize_does_not_open_or_fault_session(self):
        with (
            patch("gpu_bridge.sessions.shared_worker.Worker.start", side_effect=AssertionError) as start,
            Session("gpu", approved=True, device="0000:01:00.0", seconds=4) as s,
        ):
            frame = bytes(MAX)
            self.assertEqual(s.submit(Job("diff", frame, frame)).result(2), 0)
            start.assert_not_called()
            stats = s.status()
            self.assertEqual(stats["reasons"], {"budget": 1})
            self.assertEqual(stats["gpu_budget"], {"bytes_left": MAX, "groups_left": 16})
            self.assertFalse(stats["failed"])
            self.assertEqual(stats["fallbacks"], 0)

    def test_shortcuts_skip_dispatch_and_do_not_train(self):
        jobs = [
            (Job("diff", b"abcd", bytes(range(97, 101))), 0),
            (Job("resize", b"abcd", dims=(1, 1, 1, 1)), b"abcd"),
            (Job("search", b"ab", keys=(b"aab", b"bbb")), [0, 0]),
        ]
        with (
            patch("gpu_bridge.sessions.shared_worker.Worker.start", side_effect=AssertionError) as start,
            Session("gpu", approved=True, device="0000:01:00.0", seconds=4) as s,
        ):
            before = s.status()["gpu_budget"]
            for job, expected in jobs:
                f = s.submit(job)
                self.assertEqual(f.result(2), expected)
                self.assertEqual(f.receipt["reason"], "shortcut")
                self.assertEqual(f.receipt["route"], "cpu")
            start.assert_not_called()
            self.assertFalse(s.router.policy.times)
            self.assertEqual(s.status()["gpu_budget"], before)

    def test_native_search_duplicates_borders_and_binary(self):
        data = b"ababa" + bytes(4)
        keys = (b"aba", b"ab", b"aba", bytes(2), bytes(1), b"ababa", b"ababa" * 2)
        self.assertEqual(native(Job("search", data, keys=keys)), [2, 2, 2, 3, 4, 1, 0])
        # A repeated prefix can be longer than one byte.
        keys = (b"abcab", b"abc", b"abcab", b"abcabc")
        self.assertEqual(native(Job("search", b"abcabcab", keys=keys)), [2, 2, 2, 1])

    def test_accounting_and_exact_boundaries(self):
        diff = Job("diff", bytes(4), bytes(4))
        resize = Job("resize", bytes(4), dims=(1, 1, 2, 1))
        search = Job("search", b"ab", keys=(b"a", b"a"))
        self.assertEqual([j.device_bytes for j in (diff, resize, search)], [8, 12, 4])
        budget = GPUAllowance()
        budget.charge([diff, resize, search])
        before = {"bytes_left": MAX - 24, "groups_left": 15}
        self.assertEqual(budget.remaining(), before)
        with self.assertRaises(ValueError):
            budget.charge([Job("sum", bytes(MAX - 23))])
        self.assertEqual(budget.remaining(), before)
        budget.charge([Job("sum", bytes(MAX - 24))])
        self.assertFalse(budget.fits(1))
        self.assertEqual(budget.remaining(), {"bytes_left": 0, "groups_left": 14})

    def test_current_reference_can_veto_calibration_and_qualified_dispatch(self):
        dense = Job("search", b"aaaa", keys=(b"aa",))
        sparse = Job("search", b"bbbb", keys=dense.keys)
        budget = GPUAllowance()
        sent = []
        clock = 0
        device_cost = 400

        def reference(job):
            nonlocal clock
            clock += 1000 if job == dense else 500
            return native(job)

        class Backend:
            def run(self, jobs):
                nonlocal clock
                budget.charge(jobs)
                sent.append(jobs)
                clock += device_cost
                return [[3] if j == dense else [0] for j in jobs]

            def close(self):
                pass

        with (
            Router(Backend, calibrate=True, fits=budget.fits, retain=True) as router,
            patch("gpu_bridge.routing.warm.perf_counter_ns", lambda: clock),
            patch("gpu_bridge.routing.warm.native", reference),
        ):
            def dispatch(*jobs):
                group = [(j, JobFuture(), "fixture", clock) for j in jobs]
                router._process(group)
                for job, future, _, _ in group:
                    self.assertEqual(future.result(1), [3] if job == dense else [0])
                return [entry[1].receipt for entry in group]

            key = router.policy.key(dense)
            self.assertEqual(key, router.policy.key(sparse))
            self.assertTrue(dispatch(dense)[0]["cold"])
            self.assertFalse(router.policy.times)
            self.assertEqual(dispatch(dense)[0]["reason"], "calibration")
            before = budget.remaining()
            # 400 is exactly 80% of 500: not a strict win for this request.
            skipped, = dispatch(sparse)
            self.assertEqual((skipped["route"], skipped["reason"]), ("cpu", "not-faster"))
            self.assertNotIn("device_ns", skipped)
            self.assertEqual(budget.remaining(), before)
            self.assertEqual(list(router.policy.times[key]), [(1000, 400)])

            device_cost = 200
            for _ in range(2):
                self.assertEqual(dispatch(dense)[0]["reason"], "calibration")
            self.assertTrue(router.policy.use(sparse))  # History alone would qualify.
            before = budget.remaining()
            # Even with two newer, faster samples, the slowest still vetoes
            # the cheap peer. The expensive peer can use the same batch.
            skipped, selected = dispatch(sparse, dense)
            self.assertEqual(skipped["reason"], "not-faster")
            self.assertEqual(selected["reason"], "qualified")
            self.assertEqual(selected["batch"], 1)
            self.assertEqual(sent, [[dense]] * 5)
            self.assertEqual(budget.remaining(), {
                "groups_left": before["groups_left"] - 1,
                "bytes_left": before["bytes_left"] - dense.device_bytes,
            })
            self.assertEqual(list(router.policy.times[key]), [(1000, 400)] + [(1000, 200)] * 3)

    def test_admission_fault_keeps_cpu_queue_alive(self):
        def broken(size):
            raise RuntimeError("admission unavailable")

        with Router(object, calibrate=True, fits=broken) as r:
            for value in (1, 2):
                f = r.submit(Job("sum", bytes([value])))
                self.assertEqual(f.result(2), value)
                self.assertEqual(f.receipt["reason"], "fault")
            self.assertTrue(r.failed)

    def test_group_limit_is_independent_of_bytes(self):
        budget = GPUAllowance()
        jobs = [Job("sum", b"a")] * 4
        for _ in range(16):
            budget.charge(jobs)
        self.assertFalse(budget.fits(1))
        with self.assertRaises(ValueError):
            budget.charge(jobs)
        self.assertEqual(budget.remaining(), {"bytes_left": MAX - 64, "groups_left": 0})

    def test_skip_only_peers_that_do_not_fit(self):
        budget = GPUAllowance()
        budget.charge([Job("sum", bytes(MAX - 4))])
        sent = []

        class Backend:
            def run(self, jobs):
                budget.charge(jobs)
                sent.append(jobs)
                return [native(j) for j in jobs]

            def close(self):
                pass

        jobs = [Job("sum", data) for data in (b"ab", b"abc", b"cd")]
        group = [(j, JobFuture(), "fixture", perf_counter_ns()) for j in jobs]
        # Present one deterministic batch, independent of thread scheduling.
        with Router(Backend, calibrate=True, fits=budget.fits, retain=True) as r:
            r._process(group)
            self.assertEqual([f.result(1) for _, f, _, _ in group], [195, 294, 199])
            self.assertEqual(sent, [[jobs[0], jobs[2]]])
            self.assertEqual(budget.remaining(), {"bytes_left": 0, "groups_left": 14})
            self.assertFalse(r.failed)
            self.assertEqual([row["reason"] for row in r.history].count("budget"), 1)
