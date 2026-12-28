import unittest
from unittest.mock import patch

from gpu_bridge.api.bridge import Bridge


class Routing(unittest.TestCase):
    def setUp(self):
        self.b = Bridge(cpu_lab=True)
        self.keys = (b'aa',)
        self.b.cache('a', b'aaa')

    def test_default_and_permission(self):
        safe = Bridge()
        safe.cache('a', b'aaa')
        with patch('gpu_bridge.compute.candidate.isolated') as worker:
            self.assertEqual(safe.search('a', self.keys), [2])
            self.assertEqual(safe.route, 'native')
            with self.assertRaises(PermissionError):
                safe.calibrate('a', self.keys)
            worker.assert_not_called()

    def test_real_cpu_trial(self):
        stats = self.b.calibrate('a', self.keys, pairs=2)
        self.assertEqual(stats.pairs, 2)
        self.assertGreater(stats.device, 0)
        self.assertEqual(self.b.search('a', self.keys, psi=0, age=0), [2])
        self.assertEqual(self.b.route, 'native')

    def train(self, device=1):
        with patch('gpu_bridge.api.bridge._pair', return_value=(10, device)):
            for _ in range(3):
                self.b.calibrate('a', self.keys)

    def test_selection_pressure_replacement_and_failure(self):
        self.train()
        with patch('gpu_bridge.compute.candidate.isolated', return_value=[2]) as call:
            for kwargs in ({}, dict(psi=10, age=0), dict(psi=0, age=3)):
                self.b.search('a', self.keys, **kwargs)
                self.assertEqual(self.b.route, 'native')
            self.b.search('a', (b'a',), psi=0, age=0)
            call.assert_not_called()
            self.assertEqual(self.b.search('a', self.keys, psi=0, age=0), [2])
            self.assertEqual(self.b.route, 'verified')
            call.return_value = [0]
            self.assertEqual(self.b.search('a', self.keys, psi=0, age=0), [2])
            self.assertEqual(self.b.route, 'retry')
            self.b.search('a', self.keys, psi=0, age=0)
            self.assertEqual(self.b.route, 'native')
            self.train()
            self.b.cache('a', b'aaaa')
            self.assertEqual(self.b.search('a', self.keys, psi=0, age=0), [3])
            self.assertEqual(self.b.route, 'native')

    def test_slow_or_failed_calibration_invalidates(self):
        self.train(12)
        with patch('gpu_bridge.compute.candidate.isolated') as call:
            self.b.search('a', self.keys, psi=0, age=0)
            call.assert_not_called()
        self.train()
        with patch('gpu_bridge.api.bridge._pair', side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.b.calibrate('a', self.keys)
        self.b.search('a', self.keys, psi=0, age=0)
        self.assertEqual(self.b.route, 'native')

    def test_bounded_host_store(self):
        b = Bridge(budget=4)
        b.cache('a', b'abc')
        b.cache('b', b'xyz')
        with self.assertRaises(KeyError):
            b.search('a', self.keys)
        with self.assertRaises(ValueError):
            b.cache('b', b'12345')
        self.assertEqual(b.search('b', (b'x',)), [1])
