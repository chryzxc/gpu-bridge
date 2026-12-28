import unittest
from dataclasses import replace

from gpu_bridge.devices.lab_guard import Limits, Sample, Guard


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.policy = Limits('fixture-A', 70, 2, 4096, 1024, 5)
        self.sample = Sample('fixture-A', 10, 40, 8192)

    def test_closed_by_default(self):
        with self.assertRaises(PermissionError):
            Guard(self.policy).start(self.sample, 10, 4096)

    def test_refuse_untrusted_inputs(self):
        for change in [dict(device='fixture-B'), dict(at=11), dict(at=7),
                       dict(temp=70), dict(temp=float('nan')), dict(free=5119),
                       dict(free=True), dict(temp=None)]:
            with self.subTest(change=change), self.assertRaises(PermissionError):
                Guard(self.policy, opted_in=True).start(replace(self.sample, **change), 10, 4096)
        for size in (0, -1, 4097, True):
            with self.assertRaises(PermissionError):
                Guard(self.policy, opted_in=True).start(self.sample, 10, size)

    def test_heartbeat_and_latched_shutdown(self):
        for sample, now in [(replace(self.sample, temp=71), 11), (self.sample, 13),
                            (replace(self.sample, at=15), 15), (None, 11),
                            (replace(self.sample, free=1023), 11), (self.sample, 9)]:
            guard = Guard(self.policy, opted_in=True)
            guard.start(self.sample, 10, 4096)
            guard.check(replace(self.sample, free=4096), 10.5)
            with self.assertRaises(PermissionError):
                guard.check(sample, now)
            with self.assertRaises(PermissionError):
                guard.start(self.sample, 10, 4096)

    def test_prelaunch_rechecks_allocation_not_just_reserve(self):
        guard = Guard(self.policy, opted_in=True)
        guard.start(self.sample, 10, 4096)
        guard.check(replace(self.sample, free=5120), 10, before_start=True)
        with self.assertRaises(PermissionError):
            guard.check(replace(self.sample, free=5119), 10, before_start=True)
        with self.assertRaises(PermissionError):
            guard.check(self.sample, 10)

    def test_spawn_requires_a_recent_prelaunch_read_not_a_heartbeat(self):
        guard = Guard(self.policy, opted_in=True)
        guard.start(self.sample, 10, 4096)
        self.assertFalse(guard.permits_launch(10))
        guard.check(replace(self.sample, at=11), 11.5, before_start=True)
        self.assertFalse(guard.permits_launch(11))
        self.assertTrue(guard.permits_launch(13))
        self.assertFalse(guard.permits_launch(13.01))
        guard.check(replace(self.sample, at=13, free=1024), 13.25)
        self.assertFalse(guard.permits_launch(13.25))

    def test_cleanup_on_abort(self):
        calls = []
        guard = Guard(self.policy, opted_in=True)
        with self.assertRaises(PermissionError):
            with guard.session(self.sample, 10, 4096, lambda: calls.append('closed')):
                guard.check(None, 11)
        self.assertEqual(calls, ['closed'])

    def test_cpu_only_dry_run(self):
        from gpu_bridge.compute.resident import Search, PoCL
        worker = None

        def cleanup():
            if worker is not None:
                worker.clear()

        guard = Guard(self.policy, opted_in=True)
        with guard.session(self.sample, 10, 4096, cleanup):
            worker = Search(PoCL(), budget=4096, block=128)
            guard.check(self.sample, 10.25)
            self.assertEqual(worker.count(b'ababa', b'aba', psi=0), 2)
            self.assertEqual(worker.launches, 1)
            guard.check(self.sample, 10.5)
        self.assertEqual(worker.used, 0)
        with self.assertRaises(PermissionError):
            guard.check(self.sample, 11)
