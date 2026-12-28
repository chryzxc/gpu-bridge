"""Opt-in CPU screening on an isolated hosted runner, never hardware evidence."""
import json
import os
import subprocess
from math import isfinite
from statistics import median
from time import perf_counter
import tempfile
import unittest
import sys
from pathlib import Path


class SearchScreen(unittest.TestCase):
    @unittest.skipUnless(os.getenv('BRIDGE_SCREEN_HOST') == 'github-hosted' and
                         os.getenv('OCL_ICD_VENDORS') == '/etc/OpenCL/vendors/pocl.icd',
                         'hosted CPU runner only')
    def test_session_screen(self):
        from gpu_bridge.sessions.shared import exchange
        root = Path(__file__).resolve().parents[1]
        started = perf_counter()
        with subprocess.Popen(
            [sys.executable, '-B', 'gpu-bridge', 'session', '--backend', 'native',
             '--seconds', '50'], cwd=root, stdout=subprocess.PIPE, text=True,
        ) as session:
            path = json.loads(session.stdout.readline())['socket']
            startup_ms = (perf_counter() - started) * 1000
            try:
                raw = subprocess.check_output(
                    ['node', 'benchmarks/session_screen.cjs', path], cwd=root, timeout=40)
                status = exchange(path, {'status': True})
                self.assertEqual(status['backend'], 'native')
                self.assertEqual(status['operations'], {'search': 2 * 3 * (32 + 1)})
                self.assertFalse(status['failed'])
                self.assertEqual(status['fallbacks'], 0)
                self.assertEqual(status['launches'], 0)
            finally:
                self.assertEqual(exchange(path, {'stop': True}), {'stopping': True})
        self.assertEqual(session.returncode, 0)
        cases = json.loads(raw)
        self.assertEqual([case['bytes'] for case in cases], [65536, 262144, 1048576])
        for case in cases:
            rows = case['rounds']
            self.assertEqual(len(rows), 32)
            for row in rows:
                self.assertEqual(set(row), {'node', 'session', 'binary', 'cli'})
                self.assertTrue(all(isfinite(ms) and ms > 0 for ms in row.values()))
            report = {'bytes': case['bytes'], 'rounds': len(rows)}
            for mode in ('node', 'session', 'binary', 'cli'):
                times = sorted(row[mode] for row in rows)
                report[mode] = {'median_ms': median(times), 'p95_ms': times[30]}
            for mode in ('session', 'binary'):
                for other in ('node', 'cli', 'session'):
                    if mode != other:
                        report[mode + '_faster_than_' + other] = sum(
                            row[mode] < row[other] for row in rows)
            self.assertEqual(sum(list(r).index('binary') < list(r).index('session')
                                 for r in rows), 16)
            for mode in ('node', 'session', 'binary', 'cli'):
                self.assertEqual(sorted(list(r).index(mode) for r in rows),
                                 sorted(list(range(4)) * 8))
            print('SESSION_SCREEN', json.dumps(report), flush=True)
        print('SESSION_SETUP', json.dumps({'startup_ms': startup_ms,
                                           'searches': status['completed']}), flush=True)

    @unittest.skipUnless(os.getenv('BRIDGE_SCREEN_HOST') == 'github-hosted',
                         'hosted CPU runner only')
    def test_build_report(self):
        reporter = str(Path(__file__).resolve().parents[1] / 'node' / 'build-report.cjs')

        def report(data, *args):
            return subprocess.run(['node', reporter, *args], input=data, capture_output=True,
                                  timeout=5)

        for data, counts in [(b'', [0, 0, 0]),
                             (b'\xffWARN ERRORretryretry\0', [1, 1, 2]),
                             (b' ' * (65536 - 4) + b'WARNretry', [0, 1, 1]),
                             (b' ' * (65536 - 2) + b'ERROR', [1, 0, 0]),
                             (b'x' * (1048576 - 1) + b'retryWARN', [0, 1, 1])]:
            with self.subTest(size=len(data)):
                result = report(data)
                self.assertEqual(result.returncode, 0)
                self.assertEqual(result.stderr, b'')
                self.assertEqual(json.loads(result.stdout), {
                    'via': 'node', 'bytes': len(data), 'ERROR': counts[0],
                    'WARN': counts[1], 'retry': counts[2],
                })
        sample = b'::notice::fixture\nERROR WARN retry retry\n'
        ci = report(sample, '--markdown')
        self.assertEqual(ci.returncode, 0)
        self.assertEqual(ci.stderr, b'')
        self.assertEqual(ci.stdout, (
            f'### Build log literals (Node CPU, {len(sample)} bytes)\n\n'
            '`ERROR`: 1 · `WARN`: 1 · `retry`: 2\n').encode())
        invalid = report(b'', '--gpu')
        self.assertEqual(invalid.returncode, 2)
        self.assertEqual(invalid.stdout, b'')

        # Exercise the documented pipe with real npm and an offline, synthetic package.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'node_modules').mkdir()
            (root / 'package.json').write_text(json.dumps({
                'name': 'build-fixture', 'private': True, 'scripts': {'build': 'node build.cjs'},
            }))
            (root / 'build.cjs').write_text(
                "require('node:fs').writeFileSync('index.html', '<h1>Built</h1>');\n"
                "console.log('WARN'); console.error('retry');\n"
                "if (process.env.FAIL_BUILD === '1') { console.error('ERROR'); process.exitCode = 7; }")
            for fail in (False, True):
                run = subprocess.run([
                    'bash', '-o', 'pipefail', '-c',
                    'npm --offline --silent run build 2>&1 | node "$1"', 'build', reporter,
                ], cwd=root, capture_output=True, timeout=12,
                    env={**os.environ, 'FAIL_BUILD': str(int(fail))})
                self.assertEqual(run.returncode, 7 if fail else 0)
                self.assertEqual(run.stderr, b'')
                self.assertEqual((root / 'index.html').read_text(), '<h1>Built</h1>')
                (root / 'index.html').unlink()
                summary = json.loads(run.stdout)
                self.assertEqual(summary['via'], 'node')
                self.assertEqual([summary[key] for key in ('ERROR', 'WARN', 'retry')],
                                 [int(fail), 1, 1])

    @unittest.skipUnless(os.getenv('BRIDGE_SCREEN_HOST') == 'github-hosted' and
                         os.getenv('OCL_ICD_VENDORS') == '/etc/OpenCL/vendors/pocl.icd',
                         'hosted CPU runner only')
    def test_application_screen(self):
        self.assertTrue(Path(__file__).with_name('screen.cjs').is_file(), 'Node screen missing')
        from gpu_bridge.compute.candidate import trial
        from gpu_bridge.sessions.shared import exchange
        with subprocess.Popen(
            [sys.executable, '-B', 'gpu-bridge', 'session', '--seconds', '10'],
            cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, text=True,
        ) as session:
            path = json.loads(session.stdout.readline())['socket']
            try:
                subprocess.run(['node', 'tests/test_build_log.cjs', path], cwd=Path(__file__).resolve().parents[1],
                               timeout=7, check=True)
                status = exchange(path, {'status': True})
                self.assertEqual(status['backend'], 'native')
                # Three individual searches, two fused cache misses, no cache-hit request.
                self.assertEqual(status['operations'], {'search': 5})
                self.assertEqual(status['fallbacks'], 0)
                self.assertEqual(status['launches'], 0)
            finally:
                exchange(path, {'stop': True})
        report = subprocess.run(['node', 'benchmarks/screen.cjs'], cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=40, check=True)
        cases = json.loads(report.stdout)
        self.assertEqual(set(cases), {'logs', 'source', 'dense'})
        for result in cases.values():
            self.assertEqual(result['pairs'], 30)
            for mode in ('node', 'cli'):
                self.assertGreater(result[mode]['median_ms'], 0)
                self.assertGreaterEqual(result[mode]['p95_ms'], result[mode]['median_ms'])
        print('NODE_SCREEN', json.dumps(cases), flush=True)
        fixture = subprocess.check_output(['node', 'benchmarks/once.cjs'], timeout=3)
        output = subprocess.check_output([sys.executable, '-B', '-m', 'gpu_bridge.bench.once'],
                                         input=fixture, timeout=15)
        result = json.loads(output)
        self.assertEqual(result['backend'], 'pocl-cpu')
        self.assertEqual(result['status'], 'verified')
        self.assertEqual(result['counts'], [128, 256, 0])
        print('ONESHOT', json.dumps(result), flush=True)
        metrics = trial()  # trial rejects mismatched batch outputs.
        self.assertEqual(set(metrics), {'native', 'cold', 'warm'})
        for row in metrics.values():
            self.assertGreater(row['median_ms'], 0)
            self.assertGreaterEqual(row['p95_ms'], row['median_ms'])
        print('CPU_OPENCL_SCREEN', json.dumps(metrics), flush=True)
