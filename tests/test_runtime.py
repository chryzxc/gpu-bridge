import io
import json
from pathlib import Path
import runpy
import subprocess
import unittest
from dataclasses import replace
from unittest.mock import patch

from gpu_bridge.devices.inventory import Capability

CLI = str(Path(__file__).resolve().parents[1] / 'gpu-bridge')


def invoke(*args, data=b'', code=0):
    p = subprocess.run([CLI, *args], input=data, capture_output=True, timeout=12)
    if p.returncode != code or b'Traceback' in p.stderr:
        raise AssertionError((p.returncode, p.stderr[:300]))
    return p.stdout.decode()


class RuntimeTests(unittest.TestCase):
    def test_assessment(self):
        row = Capability('0000:01:00.0', 1, 'fixture', False, 2**30, 2**28, True)
        rows = [row, row] + [replace(row, slot=f'0000:0{i}:00.0', **change)
                             for i, change in enumerate(({}, dict(shared=True), dict(driver=''),
                                                        dict(monitored=False), dict(allocation=1)), 2)]
        with patch('gpu_bridge.devices.inventory.enumerate_gpus', return_value=rows) as scan, \
                patch('sys.argv', [CLI, 'detect', '--approved-lab', '--details']), \
                patch('sys.stdout', new_callable=io.StringIO) as out:
            runpy.run_path(CLI, run_name='__main__')
            scan.assert_called_once_with(approved=True)
            result = json.loads(out.getvalue())
            self.assertFalse(result['gpu_enabled'])
            self.assertNotIn(row.slot, out.getvalue())
            self.assertEqual(result['assessment'], dict(ambiguous=2, shared=1, missing_driver=1,
                                                        no_monitor=1, capacity=1, candidate=1))

    def test_no_implicit_inventory(self):
        invoke('detect', '--details', code=2)
        invoke('detect', '--approved', code=2)

    def test_schedule_short_jobs_first_preserving_output_order(self):
        from gpu_bridge.api.bridge_runtime import Scheduler
        scheduler = Scheduler()
        jobs = [('aaaa', ['aa']), ('a', ['a']), ('b', ['x'])]
        with patch.object(scheduler.bridge, 'search', wraps=scheduler.bridge.search) as call:
            self.assertEqual(scheduler.batch(jobs), [[3], [1], [0]])
            self.assertEqual([c.args[1] for c in call.call_args_list], [(b'a',), (b'x',), (b'aa',)])
        self.assertEqual(scheduler.stats()['native'], 3)
        self.assertEqual(scheduler.stats()['gpu_jobs'], 0)

    def test_invalid_batch_runs_nothing(self):
        from gpu_bridge.api.bridge_runtime import Scheduler
        s = Scheduler()
        for jobs in [[], [('x', ['x'])] * 17, [('ok', ['ok']), ('x', [''])], [('x', 'x')]]:
            with self.assertRaises(ValueError):
                s.batch(jobs)
        self.assertEqual(s.stats()['native'], 0)

    def test_worker_lifecycle(self):
        output = invoke('worker', data=b'{"jobs":[["ababa",["aba","ba"]],["aa",["a"]]]}\n'
                        b'not-json\n{"jobs":[["private",[]]]}\n{"stats":true}\n')
        results = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(results[0]['counts'], [[2, 2], [2]])
        self.assertNotIn('private', output)
        self.assertEqual(results[1:3], [{'error': 'invalid request'}] * 2)
        self.assertEqual(results[3]['native'], 2)
        self.assertEqual(results[3]['rejected'], 2)
        self.assertGreaterEqual(results[3]['last_ms'], 0)

    def test_repeated_fields_reject_whole_line_without_losing_next_job(self):
        from gpu_bridge.api.bridge_runtime import serve
        out = io.StringIO()
        data = (b'{"jobs":[],"jobs":[["hidden",["h"]]]}\n'
                b'{"stats":false,"stats":true}\n'
                b'{"jobs":[["aba",["a","a"]]]}\n{"stats":true}\n')
        self.assertEqual(serve(io.BytesIO(data), out), 0)
        first, second, result, stats = map(json.loads, out.getvalue().splitlines())
        self.assertEqual([first, second], [{'error': 'invalid request'}] * 2)
        self.assertEqual(result, {'counts': [[2, 2]]})
        self.assertEqual((stats['native'], stats['rejected']), (1, 2))
        self.assertNotIn('hidden', out.getvalue())

    def test_oversize_closes_worker(self):
        self.assertIn('too large', invoke('worker', data=b'x' * 65537 + b'\n', code=2))

    def test_dashboard(self):
        dashboard = invoke('dashboard')
        for label in ('CPU', 'RAM', 'GPU disabled', 'VRAM unavailable', 'Native jobs'):
            self.assertIn(label, dashboard)
        invoke('dashboard', '--samples', '0', code=2)

    def test_approved_dashboard(self):
        with patch('gpu_bridge.devices.probe.snapshot', return_value={'free_mib': 50, 'total_mib': 100}) as sample, \
                patch('sys.argv', [CLI, 'dashboard', '--approved-lab']), \
                patch('sys.stdout', new_callable=io.StringIO) as out:
            runpy.run_path(CLI, run_name='__main__')
            sample.assert_called_once_with()
            self.assertIn('50.0 / 100.0 MiB free', out.getvalue())

    def test_worker_dashboard_and_reuse(self):
        raw = invoke('worker', data=b'{"jobs":[["aa",["a"]],["aa",["a"]]]}\n{"dashboard":true}\n')
        response, screen = map(json.loads, raw.splitlines())
        self.assertEqual(response['counts'], [[2], [2]])
        self.assertIn('Native jobs: 1', screen['dashboard'])
        self.assertIn('Reused: 1', screen['dashboard'])

    def test_worker_failed_job(self):
        from gpu_bridge.api.bridge_runtime import serve
        out = io.StringIO()
        with patch('gpu_bridge.api.bridge.Bridge.search', side_effect=TimeoutError):
            serve(io.BytesIO(b'{"jobs":[["a",["a"]]]}\n{"stats":true}\n'), out)
        failure, stats = map(json.loads, out.getvalue().splitlines())
        self.assertEqual(failure, {'error': 'search failed'})
        self.assertEqual(stats['failed'], 1)
