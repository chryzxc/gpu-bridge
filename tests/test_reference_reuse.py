"""Batch-local CPU reference reuse; no device or worker process required."""

import unittest
from time import perf_counter_ns
from unittest.mock import patch

from gpu_bridge.api.application_cli import execute
from gpu_bridge.routing.warm import Job, JobFuture, Router, native


def batch(*jobs):
    return [(j, JobFuture(), "fixture", perf_counter_ns()) for j in jobs]


class ReferenceReuse(unittest.TestCase):
    def test_overlapping_queries_scan_only_new_patterns(self):
        data = b"ababa"
        a = Job("search", data, keys=(b"aba", b"ba"))
        b = Job("search", data, keys=(b"ba", b"b", b"aba", b"b"))
        c = Job("search", data, keys=(b"b", b"aba"))
        d = Job("search", b"aaaaa", keys=c.keys)
        with patch("gpu_bridge.routing.warm.native", wraps=native) as compute:
            results, route = execute(((a, b, c, d), (a,)), "native", None, False)
        self.assertEqual(route, "native")
        self.assertEqual(results, [[[2, 2], [2, 2, 2, 2], [2, 2], [0, 0]], [[2, 2]]])
        self.assertEqual(
            [call.args[0] for call in compute.call_args_list],
            [a, Job("search", data, keys=(b"b",)), d, a],
        )

    def test_reused_results_are_independent_and_not_candidate_samples(self):
        job = Job("search", b"aaaa", keys=(b"aa", b"a"))
        partial = Job("search", job.data, keys=(b"a", b"aaa"))
        group = batch(job, partial, job)
        sent = []

        class Candidate:
            def run(self, jobs):
                sent.extend(jobs)
                return [[3, 4]]

            def close(self):
                pass

        with Router(Candidate, calibrate=True, retain=True) as router:
            router._process(group)
            first, second, third = [row[1] for row in group]
            self.assertEqual(sent, [job])
            self.assertEqual(first.receipt["route"], "verified")
            self.assertEqual(first.receipt["batch"], 1)
            self.assertEqual(second.result(1), [4, 2])
            third.result(1)[0] = -1
            self.assertEqual(first.result(1), [3, 4])
            for f in (second, third):
                self.assertEqual(f.receipt["reason"], "reused")
                self.assertEqual(f.receipt["route"], "cpu")
                self.assertNotIn("device_ns", f.receipt)
            self.assertFalse(router.policy.times)

            # Cold startup suppresses every sample. On the second dispatch
            # only the full baseline should train its own timing bucket.
            warm = batch(job, partial, job)
            clock = perf_counter_ns()

            def tick():
                nonlocal clock
                clock += 1
                return clock

            def timed_native(query):
                nonlocal clock
                # A reused peer in the same bucket is faster than the full scan.
                clock += 100 if query == job else 10
                return native(query)

            with patch("gpu_bridge.routing.warm.perf_counter_ns", tick), patch("gpu_bridge.routing.warm.native", timed_native):
                router._process(warm)
            self.assertEqual(sent, [job, job])
            self.assertFalse(warm[0][1].receipt["cold"])
            self.assertEqual(warm[1][1].receipt["reason"], "reused")
            self.assertEqual(warm[2][1].receipt["reason"], "reused")
            key = router.policy.key(job)
            self.assertNotEqual(key, router.policy.key(partial))
            self.assertEqual(set(router.policy.times), {key})
            full = warm[0][1].receipt
            self.assertLess(warm[2][1].receipt["cpu_ns"], full["cpu_ns"])
            self.assertEqual(
                list(router.policy.times[key]), [(full["cpu_ns"], full["device_ns"])]
            )

    def test_bad_search_length_does_not_cache_a_partial_count(self):
        first = Job("search", b"ab", keys=(b"a", b"b"))
        second = Job("search", first.data, keys=(b"a",))
        group = batch(first, second)
        with Router() as router, patch("gpu_bridge.routing.warm.native", side_effect=[[42], [1]]):
            router._process(group)
            with self.assertRaises(ValueError):
                group[0][1].result(1)
            self.assertEqual(group[1][1].result(1), [1])

    def test_verified_search_results_are_independent_of_the_backend(self):
        a = Job("search", b"aba", keys=(b"a",))
        b = Job("search", b"bab", keys=(b"b",))
        group = batch(a, b)
        first, second = [row[1] for row in group]
        counts = [2]
        rows = [counts, counts]

        class Candidate:
            def run(self, jobs):
                return rows

            def close(self):
                pass

        # A callback runs before the next future is completed. Even when
        # equal answers share storage in the backend, clients must not.
        first.add_done_callback(lambda f: f.result().clear())
        with Router(Candidate, calibrate=True, retain=True) as router:
            router._process(group)
            self.assertEqual(first.result(1), [])
            self.assertEqual(second.result(1), [2])
            self.assertEqual(counts, [2])
            counts.clear()
            self.assertEqual(second.result(1), [2])
            for future in (first, second):
                self.assertEqual(future.receipt["route"], "verified")
                self.assertEqual(future.receipt["batch"], 2)

    def test_callback_cannot_poison_later_search_results(self):
        job = Job("search", b"aaaa", keys=(b"aa",))
        group = batch(job, job)
        group[0][1].add_done_callback(lambda f: f.result().clear())
        with Router() as router:
            router._process(group)
            self.assertEqual(group[1][1].result(1), [3])
            self.assertEqual(group[1][1].receipt["reason"], "reused")

    def test_verified_batch_does_not_return_shared_child_lists(self):
        job = Job("search", b"aaa", keys=(b"aa",))
        counts = [2]
        child_rows = [[counts, counts]]
        with patch("gpu_bridge.compute.candidate.isolated", return_value=child_rows):
            results, route = execute(((job, job),), "pocl", None, True)
        self.assertEqual(route, "pocl")
        self.assertEqual(results, [[[2], [2]]])
        results[0][0].clear()
        self.assertEqual(results[0][1], [2])
        self.assertEqual(counts, [2])

    def test_only_identical_non_search_operations_share_work(self):
        data = bytes(range(8))
        a = Job("resize", data, dims=(2, 1, 1, 2))
        b = Job("resize", data, dims=(1, 2, 1, 2))
        c = Job("diff", data, data)
        d = Job("diff", data, bytes(8))
        with patch("gpu_bridge.routing.warm.native", wraps=native) as compute:
            results, _ = execute(((a, a, b, b), (c, d, d, c)), "native", None, False)
        self.assertEqual(results, [[data[:4] * 2] * 2 + [data, data], [0, 2, 2, 0]])
        self.assertEqual(compute.call_count, 4)

    def test_failed_and_cancelled_jobs_leave_no_reusable_value(self):
        job = Job("sum", b"a")
        group = batch(job, job, job, job)
        group[0][1].cancel()
        with Router() as router, patch("gpu_bridge.routing.warm.native", side_effect=[ValueError(), 97]) as work:
            router._process(group)
            self.assertTrue(group[0][1].cancelled())
            with self.assertRaises(ValueError):
                group[1][1].result(1)
            self.assertEqual(group[2][1].result(1), 97)
            self.assertEqual(group[3][1].result(1), 97)
            self.assertEqual(work.call_count, 2)
