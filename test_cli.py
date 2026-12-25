"""Exercise the command as a user would; inventory uses synthetic devices only."""
import io
import json
from pathlib import Path
import runpy
import subprocess
import unittest
from unittest.mock import patch

from inventory import Capability

CLI = str(Path(__file__).with_name('gpu-bridge').resolve())


class CommandTests(unittest.TestCase):
    def invoke(self, *args, code=0):
        self.assertTrue(Path(CLI).is_file(), 'missing gpu-bridge command')
        result = subprocess.run([CLI, *args], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, code, result.stderr)
        if code:
            self.assertFalse(result.stdout)
            self.assertNotIn('Traceback', result.stderr)
            return result.stderr
        return json.loads(result.stdout)

    def test_native_search(self):
        self.assertEqual(self.invoke('search', 'ababa', 'aba', 'ba'),
                         {'route': 'native', 'counts': [2, 2]})

    def test_status(self):
        self.assertEqual(self.invoke('status'), {'route': 'native', 'gpu_enabled': False})

    def test_benchmark(self):
        result = self.invoke('benchmark')
        self.assertEqual(result['route'], 'native')
        self.assertGreater(result['median_ms'], 0)
        self.assertEqual(result['samples'], 5)

    def test_invalid_pattern(self):
        self.assertIn('patterns', self.invoke('search', 'x', 'y' * 33, code=2))

    def test_no_enable_switch(self):
        self.invoke('enable', code=2)

    def test_inventory_requires_consent(self):
        self.assertIn('--approved-lab', self.invoke('detect', code=2))

    def test_inventory_summary(self):
        row = Capability('0000:01:00.0', 1, 'synthetic', False, 2**30, 2**28, True)
        with patch('inventory.enumerate_gpus', return_value=(row,)) as scan, \
                patch('sys.argv', [CLI, 'detect', '--approved-lab']), \
                patch('sys.stdout', new_callable=io.StringIO) as out:
            runpy.run_path(CLI, run_name='__main__')
            scan.assert_called_once_with(approved=True)
            self.assertEqual(json.loads(out.getvalue()), {'devices': 1, 'gpu_enabled': False,
                                                         'dedicated_devices': 1})
