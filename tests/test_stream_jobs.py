"""Synthetic contracts for application adapters."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class StreamJobs(unittest.TestCase):
    def cli(self, *args, data=b'', path='', code=0):
        p = subprocess.run([sys.executable, '-B', 'gpu-bridge', *args], input=data,
                           capture_output=True, timeout=12,
                           env=dict(os.environ, GPU_BRIDGE_SESSION=path))
        self.assertEqual(p.returncode, code, p.stderr[:400])
        if code:
            self.assertFalse(p.stdout)
            self.assertNotIn(b'Traceback', p.stderr)
        else:
            return json.loads(p.stdout)

    def test_boundary_duplicates_and_utf8(self):
        data = b'x' * (262144 - 2) + b'aaaa' + 'é'.encode()
        row = self.cli('logs', 'aaa', 'a', 'aaa', 'é', data=data)
        self.assertEqual(row['counts'], [2, 4, 2, 1])
        self.assertEqual(row['bytes'], len(data))
        self.assertEqual(row['route'], 'native')
        self.assertEqual(len(row['jobs']), 2)
        self.assertEqual(self.cli('logs', 'x')['counts'], [0])

    def test_reject_bad_patterns(self):
        for keys in ([], [''], ['é' * 17], ['a'] * 17):
            self.cli('logs', *keys, code=2)

    def test_unavailable_and_forced_local(self):
        data = b'x' * 65536
        failed = self.cli('logs', 'x', path='relative', data=data)
        self.assertTrue(failed['fallback'])
        self.assertEqual(failed['counts'], [len(data)])
        local = self.cli('logs', '--native', 'x', path='relative', data=data)
        self.assertFalse(local['fallback'])
        self.assertEqual(local['counts'], failed['counts'])

    def test_session_logs_and_screenshots(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
            [sys.executable, '-B', 'gpu-bridge', 'session', '--seconds', '25'],
            stdout=subprocess.PIPE,
        ) as server:
            try:
                assert server.stdout is not None
                path = json.loads(server.stdout.readline())['socket']
                row = self.cli('logs', 'missing', path=path, data=b'x' * (5 * 262144))
                self.assertEqual(row['counts'], [0])
                self.assertEqual(row['route'], 'mixed')
                self.assertEqual([j['route'] for j in row['jobs']], ['session'] * 4 + ['native'])
                a, b = Path(tmp) / 'a.png', Path(tmp) / 'b.png'
                image = Image.new('RGBA', (128, 128))
                image.save(a)
                image.putpixel((127, 127), (1, 2, 3, 4))
                image.save(b)
                report = self.cli('compare', a, b, path=path)
                self.assertEqual(report['different_pixels'], 1)
                self.assertEqual(report['route'], 'session')
                self.assertEqual(report['jobs'][0]['receipt']['backend'], 'native')
                self.assertEqual(self.cli('compare', a, a, path=path)['route'], 'native')
                self.assertEqual(self.cli('compare', '--native', a, b, path=path)['route'], 'native')
            finally:
                server.terminate()
                server.wait(timeout=3)
