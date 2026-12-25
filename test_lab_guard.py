import unittest
from dataclasses import replace

from lab_guard import Limits, Sample, Guard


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

    def test_cleanup_on_abort(self):
        calls = []
        guard = Guard(self.policy, opted_in=True)
        with self.assertRaises(PermissionError):
            with guard.session(self.sample, 10, 4096, lambda: calls.append('closed')):
                guard.check(None, 11)
        self.assertEqual(calls, ['closed'])
