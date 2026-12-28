import unittest
from time import monotonic
from unittest.mock import patch

from gpu_bridge.devices.lab_guard import Limits, Sample
from tests.test_session import cpu
from gpu_bridge.routing.warm import Job
from gpu_bridge.devices.warm_lab import run


class Lab(unittest.TestCase):
    def test_verified_groups_do_not_share_child_storage(self):
        limits = Limits("0000:12:01.0", 65, 0.5, 8 << 20, 2 << 30, 5)
        job = Job("search", b"aaa", keys=(b"aa",))
        row = [[2]]

        def sample():
            return Sample(limits.device, monotonic(), 30, 4 << 30)

        with patch("gpu_bridge.compute.candidate.isolated", return_value=[row, row]):
            results, status = run(
                ((job,), (job,)), limits=limits, approved=True, factory=cpu, sample=sample
            )
        self.assertEqual(status, "verified")
        self.assertEqual(results, [[[2]], [[2]]])
        results[0][0].clear()
        self.assertEqual(results[1][0], [2])
        self.assertEqual(row, [[2]])

    def test_supervision(self):
        limits = Limits("0000:12:01.0", 65, 0.5, 8 << 20, 2 << 30, 5)
        jobs = ((Job("sum", b"abc"),), (Job("diff", bytes(4), bytes(4)),))

        def sample():
            return Sample(limits.device, monotonic(), 30, 4 << 30)

        with self.assertRaises(PermissionError):
            run(jobs, limits=limits)
        with patch("gpu_bridge.compute.candidate.isolated") as child:
            with self.assertRaises(PermissionError):
                run(
                    jobs,
                    limits=limits,
                    approved=True,
                    factory=cpu,
                    sample=lambda: Sample(limits.device, monotonic(), 65, 4 << 30),
                )
            child.assert_not_called()
            child.return_value = [[294], [False]]
            self.assertEqual(
                run(jobs, limits=limits, approved=True, factory=cpu, sample=sample),
                ([[294], [0]], "native"),
            )
        self.assertEqual(
            run(jobs, limits=limits, approved=True, factory=cpu, sample=sample),
            ([[294], [0]], "verified"),
        )
