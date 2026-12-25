"""Opt-in CPU screening on an isolated hosted runner, never hardware evidence."""
import json
import subprocess
import unittest
from pathlib import Path


class SearchScreen(unittest.TestCase):
    def test_application_screen(self):
        self.assertTrue(Path(__file__).with_name('screen.cjs').is_file(), 'Node screen missing')
        from candidate import trial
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
        print('CPU_OPENCL_SCREEN', json.dumps(trial()), flush=True)
