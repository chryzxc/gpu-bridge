import json
import subprocess
import sys
import unittest
from pathlib import Path
from time import monotonic, perf_counter
from unittest.mock import patch

from gpu_bridge.devices.lab_guard import Sample
from tests.test_session import LIMITS, cpu


class LogScan(unittest.TestCase):
    def test_pipe(self):
        result = subprocess.run([sys.executable, '-B', '-m', 'gpu_bridge.api.logscan',
                                 'aa', 'timeout'], input=b'aaa timeout', capture_output=True,
                                timeout=10, check=True)
        self.assertEqual(json.loads(result.stdout), {'counts': [2, 1], 'status': 'native', 'stats': {}})
        self.assertFalse(result.stderr)

    def test_bounds_before_dispatch(self):
        from gpu_bridge.api.logscan import scan
        with patch('gpu_bridge.devices.lab_linux.run_batches') as worker:
            for sources in ((), (b'',), (b'x',) * 17, (b'x' * (1 << 20), b'y')):
                with self.assertRaises(ValueError):
                    scan(sources, (b'x',), approved=True, limits=LIMITS)
            worker.assert_not_called()

    def test_inclusive_limits(self):
        from gpu_bridge.api.logscan import scan
        sources = (b'x' * 65536,) * 16
        self.assertEqual(scan(sources, (b'y',))['counts'], [0])
        with patch('gpu_bridge.devices.lab_linux.run_batches') as worker:
            for keys in ((), (b'',), (b'z' * 33,), (b'a',) * 17):
                with self.assertRaises(ValueError):
                    scan(sources, keys, approved=True, limits=LIMITS)
            worker.assert_not_called()

    def test_supervised_only(self):
        from gpu_bridge.api.logscan import scan
        with patch('gpu_bridge.devices.lab_linux.run_batches', return_value=([[[1]], [[0]]], 'retry', {})) as worker:
            args = ((b'a', b'b'), (b'ab',))
            self.assertEqual(scan(*args)['counts'], [0])  # no cross-file match
            worker.assert_not_called()
            report = scan(args[0], (b'a',), approved=True, limits=LIMITS)
            worker.assert_called_once_with((((b'a', (b'a',)),), ((b'b', (b'a',)),)),
                                           limits=LIMITS, approved=True, cancel=None)
            self.assertEqual(report, {'counts': [1], 'status': 'retry', 'stats': {}})

    def test_runner_output(self):
        from gpu_bridge.compute import search_session
        from gpu_bridge.api.logscan import scan
        fixture = ('import unittest\nclass Demo(unittest.TestCase):\n'
                   '    def test_ok(self): pass\n'
                   '    @unittest.skip("fixture")\n    def test_skip(self): pass\n'
                   'unittest.main(verbosity=2)')
        sources = tuple(subprocess.run([sys.executable, '-I', '-B', '-c', fixture],
                                       capture_output=True, timeout=10, check=True).stderr
                        for _ in range(2))
        keys = (b'... ok', b'... skipped', b'... FAIL')
        start = perf_counter()
        baseline = scan(sources, keys)
        elapsed = perf_counter() - start
        self.assertEqual(baseline['counts'], [2, 2, 0])

        def rehearse(batches, **kwargs):
            return search_session.run(batches, factory=cpu, sample=lambda: Sample(
                LIMITS.device, monotonic(), 30, 4 << 30), **kwargs)

        with patch('gpu_bridge.devices.lab_linux.run_batches', side_effect=rehearse):
            start = perf_counter()
            result = scan(sources, keys, approved=True, limits=LIMITS)
            duration = perf_counter() - start
        self.assertEqual(result['status'], 'verified')
        self.assertEqual(result['counts'], baseline['counts'])
        self.assertEqual(result['stats']['launches'], 2)
        print('LOGSCAN', sum(map(len, sources)), 'bytes native_s', elapsed, 'pocl_cpu_s', duration)
