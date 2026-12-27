"""Opt-in CPU screening on an isolated hosted runner, never hardware evidence."""
import json
import os
import subprocess
import unittest
import sys
from pathlib import Path


class SearchScreen(unittest.TestCase):
    @unittest.skipUnless(os.getenv('BRIDGE_SCREEN_HOST') == 'github-hosted' and
                         os.getenv('OCL_ICD_VENDORS') == '/etc/OpenCL/vendors/pocl.icd',
                         'hosted CPU runner only')
    def test_application_screen(self):
        self.assertTrue(Path(__file__).with_name('screen.cjs').is_file(), 'Node screen missing')
        from candidate import trial
        from shared import exchange
        with subprocess.Popen(
            [sys.executable, '-B', 'gpu-bridge', 'session', '--seconds', '10'],
            cwd=Path(__file__).parent, stdout=subprocess.PIPE, text=True,
        ) as session:
            path = json.loads(session.stdout.readline())['socket']
            try:
                subprocess.run(['node', 'test_build_log.cjs', path], cwd=Path(__file__).parent,
                               timeout=7, check=True)
                status = exchange(path, {'status': True})
                self.assertEqual(status['backend'], 'native')
                self.assertEqual(status['operations'], {'search': 2})
            finally:
                exchange(path, {'stop': True})
        report = subprocess.run(['node', 'screen.cjs'], cwd=Path(__file__).parent,
                                capture_output=True, text=True, timeout=40, check=True)
        cases = json.loads(report.stdout)
        self.assertEqual(set(cases), {'logs', 'source', 'dense'})
        for result in cases.values():
            self.assertEqual(result['pairs'], 30)
            for mode in ('node', 'cli'):
                self.assertGreater(result[mode]['median_ms'], 0)
                self.assertGreaterEqual(result[mode]['p95_ms'], result[mode]['median_ms'])
        print('NODE_SCREEN', json.dumps(cases), flush=True)
        fixture = subprocess.check_output(['node', 'once.cjs'], timeout=3)
        output = subprocess.check_output([sys.executable, '-B', 'once.py'],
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
