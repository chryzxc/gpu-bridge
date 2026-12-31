"""Discovery tests never sample the runner's processes."""
import json
import os
import subprocess
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class Discovery(unittest.TestCase):
    def fake_proc(self, root, uid):
        from gpu_bridge.api import discovery
        mocked = patch.object(discovery, 'os', wraps=os)
        proc = mocked.start()
        self.addCleanup(mocked.stop)
        proc.O_RDONLY, proc.O_DIRECTORY, proc.O_NOFOLLOW = os.O_RDONLY, os.O_DIRECTORY, os.O_NOFOLLOW
        # Freeze enumeration before the PID replacement mutates the directory.
        with os.scandir(root) as entries:
            proc.scandir.return_value = nullcontext(list(entries))
        proc.getpid.return_value = 1
        proc.getuid.return_value = uid
        return proc

    def test_snapshot_pins_directory_across_pid_reuse(self):
        from gpu_bridge.api import discovery
        with TemporaryDirectory() as root:
            pid = Path(root) / '42'
            pid.mkdir()
            (pid / 'stat').write_bytes(b'42 (task ) (name)) S ' + b'0 ' * 10 +
                                       b'17 23 ' + b'0 ' * 6 + b'91')

            def replace_after_check(fd):
                owner = os.fstat(fd)
                pid.rename(Path(root) / 'old')
                pid.mkdir()
                (pid / 'stat').write_bytes(b'replacement')
                return owner

            proc = self.fake_proc(root, pid.stat().st_uid)
            proc.fstat.side_effect = replace_after_check
            with patch.object(discovery, 'monotonic', return_value=5):
                self.assertEqual(discovery.snapshot(), ({(42, 91): (5, 17, 23)}, False))
            proc.fstat.assert_called_once()
            proc.close.assert_called_once_with(proc.fstat.call_args.args[0])

    def test_snapshot_skips_other_owner_before_opening_stat(self):
        from gpu_bridge.api import discovery
        with TemporaryDirectory() as root:
            pid = Path(root) / '42'
            pid.mkdir()
            proc = self.fake_proc(root, pid.stat().st_uid + 1)
            self.assertEqual(discovery.snapshot(), ({}, False))
            proc.open.assert_called_once_with(str(pid), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            proc.fstat.assert_called_once()
            proc.close.assert_called_once_with(proc.fstat.call_args.args[0])

    def test_snapshot_closes_directory_when_stat_disappears(self):
        from gpu_bridge.api import discovery
        with TemporaryDirectory() as root:
            pid = Path(root) / '42'
            pid.mkdir()
            proc = self.fake_proc(root, pid.stat().st_uid)
            self.assertEqual(discovery.snapshot(), ({}, False))
            proc.fstat.assert_called_once()
            proc.close.assert_called_once_with(proc.fstat.call_args.args[0])

    def test_gate(self):
        for options in ([], ['--approved-lab', '--samples', '61']):
            p = subprocess.run([sys.executable, '-B', 'gpu-bridge', 'discover', *options],
                               capture_output=True, timeout=5)
            self.assertEqual(p.returncode, 2)
            self.assertIn(b'--approved-lab', p.stderr)
            self.assertEqual(p.stdout, b'')

    def test_recurrence_and_identity(self):
        from gpu_bridge.api.discovery import summarize
        frames = [{(9001, 1): (i, i * 180, i * 5), (9002, i): (i, i * 400, 0),
                   (9003, 1): (i, min(i, 1) * 99, 0)} for i in range(5)]
        result = summarize(iter(frames), 100)
        self.assertNotIn('9001', json.dumps(result))
        self.assertEqual(result['profiles'][0]['pattern'], 'recurring-multicore')
        self.assertEqual(result['profiles'][0]['hot_windows'], 4)
        self.assertEqual(result['profiles'][1]['pattern'], 'intermittent')
        self.assertEqual(len(result['profiles']), 2)
        self.assertFalse(result['offload_enabled'])

    def test_live_path_with_synthetic_counters(self):
        from gpu_bridge.api import discovery
        frames = [{(7, 8): (i, 0, i * 90)} for i in range(4)]
        with patch.object(discovery, 'snapshot', side_effect=[(f, False) for f in frames]), \
                patch.object(discovery, 'sleep'), patch.object(discovery.os, 'sysconf', return_value=100):
            row = discovery.observe(3)['profiles'][0]
        self.assertEqual(row['pattern'], 'kernel-heavy')
        self.assertEqual(row['eligibility'], 'unknown')

    def test_gaps_and_regressions(self):
        from gpu_bridge.api.discovery import summarize
        frames = [{(1, 2): (0, 100, 0)}, {}, {(1, 2): (2, 500, 0)},
                  {(1, 2): (3, 0, 600)}]
        self.assertEqual(summarize(frames, 100)['profiles'], [])
