import importlib.util
import io
import json
import runpy
import subprocess
import sys
import unittest
from unittest.mock import patch


class Workloads(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('gpu_bridge.api.workloads'), 'missing workload adapter')
        from gpu_bridge.api import workloads
        return workloads

    def cli(self, *args, text=''):
        return subprocess.run([sys.executable, 'gpu-bridge', *args], input=text,
                              capture_output=True, text=True, timeout=10)

    def test_process_report(self):
        self.assertNotEqual(self.cli('hotspots').returncode, 0)
        self.assertNotEqual(self.cli('hotspots', '--approved-lab', '--samples', '0').returncode, 0)
        snapshots = [{(1, 7): ('compiler', 10)}, {(1, 7): ('compiler', 60)}]
        with patch.object(sys, 'argv', ['gpu-bridge', 'hotspots', '--approved-lab']), \
             patch('gpu_bridge.api.workloads.snapshot', side_effect=snapshots) as snapshot, \
             patch('gpu_bridge.api.workloads.sleep'), patch('gpu_bridge.api.workloads.monotonic', side_effect=[0., 1.]), \
             patch('sys.stdout', new_callable=io.StringIO) as stdout:
            runpy.run_path('gpu-bridge', run_name='__main__')
        self.assertEqual(snapshot.call_count, 2)
        self.assertEqual(json.loads(stdout.getvalue())['top'][0]['name'], 'compiler')

    def test_pid_reuse_and_multiple_cores(self):
        w = self.module()
        old = {(1, 7): ('compiler', 10), (2, 4): ('editor', 100)}
        new = {(1, 7): ('compiler', 260), (2, 9): ('editor', 500)}
        self.assertEqual(w.rank(old, new, 1, 100),
                         [{'name': 'compiler', 'core_pct': 250.0, 'eligibility': 'unknown'}])

    def test_pipe(self):
        result = self.cli('route', text=json.dumps({'text': 'ababa', 'patterns': ['aba', 'ba']}))
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual((row['counts'], row['status'], row['saved_ms']), ([2, 2], 'native', None))
        self.assertNotIn('ababa', result.stdout)
        for bad in ('{}', 'x' * 65537, '{"text":"a","patterns":["a"],"approved":true}'):
            self.assertEqual(self.cli('route', text=bad).returncode, 2)

    def test_ambiguous_requests_never_reach_search(self):
        w = self.module()
        with patch.object(w, 'route') as dispatch:
            for line in (b'{"text":"hidden","text":"ok","patterns":["o"]}',
                         b'{"text":"ab","patterns":["a"],"p\\u0061tterns":["b"]}'):
                with self.assertRaises(ValueError):
                    w.one(io.BytesIO(line))
            dispatch.assert_not_called()

    def test_lab_gate(self):
        w = self.module()
        from gpu_bridge.devices.lab_guard import Limits
        limits = Limits('0000:01:00.0', 65, .5, 65536, 2 << 30, 3)
        data, keys = b'ababa', (b'aba',)
        case = w.case_id(data, keys, limits, 'driver-v1')
        records = [w.Session(case, str(i), ((10., 7.),) * 30) for i in range(3)]
        options = dict(limits=limits, runtime='driver-v1', approved=True)
        with patch('gpu_bridge.devices.lab_linux.run', return_value=([2], 'verified')) as run:
            for rows in (records[:2], records[:1] * 3,
                         records[:2] + [w.Session(case, '2', ((10., 11.),) * 30)],
                         records[:2] + [w.Session(case, '2', ((10., float('nan')),) * 30)],
                         records[:2] + [w.Session(case, '2', ((10., 7.),) * 28 + ((10., 12.),) * 2)]):
                self.assertEqual(w.route(data, keys, sessions=rows, **options)['status'], 'native')
            self.assertEqual(w.route(b'other', keys, sessions=records, **options)['status'], 'native')
            self.assertEqual(w.route(data, keys, sessions=records, limits=limits,
                                     runtime='driver-v1')['status'], 'native')
            run.assert_not_called()
            with patch('gpu_bridge.api.workloads.monotonic', return_value=10):
                result = w.route(data, keys, sessions=records, **options)
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs['deadline'], 14.5)
            self.assertEqual(result['status'], 'verified')
            self.assertAlmostEqual(result['saved_ms'], 10 - result['seconds'] * 1000)
            run.side_effect = TimeoutError()
            fallback = w.route(data, keys, sessions=records, **options)
            self.assertEqual((fallback['status'], fallback['counts']), ('native', [2]))
            self.assertIsNone(fallback['saved_ms'])
        with patch.dict(sys.modules, {'gpu_bridge.devices.lab_linux': None}):
            fallback = w.route(data, keys, sessions=records, **options)
            self.assertEqual((fallback['status'], fallback['counts']), ('native', [2]))
            self.assertEqual(fallback['reason'], 'trial-unavailable')
            self.assertIsNone(fallback['saved_ms'])
