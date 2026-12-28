"""Exercise the command as a user would; inventory uses synthetic devices only."""
import io
import json
from pathlib import Path
import runpy
import subprocess
import unittest
from unittest.mock import patch

from gpu_bridge.devices.inventory import Capability

CLI = str(Path(__file__).resolve().parents[1] / 'gpu-bridge')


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

    def test_send_rejects_bad_patterns_before_reading_or_contacting_session(self):
        invalid = [(mode, 'extra') for mode in ('stop', 'watch', 'status', 'json', 'rgba')]
        invalid.extend([('logs',), ('logs', ''), ('logs', 'é' * 17), ('logs', *(['x'] * 17))])
        for args in invalid:
            with (
                self.subTest(args=args),
                patch('sys.argv', [CLI, 'send', 'queue', *args]),
                patch('sys.stdin') as stdin,
                patch('sys.stderr', new_callable=io.StringIO),
                patch('sys.stdout', new_callable=io.StringIO) as out,
                patch('gpu_bridge.sessions.shared.exchange', return_value={'remaining_s': 0}) as exchange,
            ):
                with self.assertRaises(SystemExit) as error:
                    runpy.run_path(CLI, run_name='__main__')
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(out.getvalue(), '')
                stdin.buffer.read.assert_not_called()
                stdin.buffer.readline.assert_not_called()
                exchange.assert_not_called()

    def test_send_logs_accepts_full_pattern_count_and_utf8_byte_limit(self):
        patterns = ['é' * 16] + ['x'] * 15
        with (
            patch('sys.argv', [CLI, 'send', 'queue', 'logs', *patterns, '--receipt']),
            patch('sys.stdin') as stdin,
            patch('sys.stdout', new_callable=io.StringIO),
            patch('gpu_bridge.sessions.shared.exchange', return_value={'result': [0] * 16}) as exchange,
        ):
            stdin.buffer.read.return_value = b'a'
            runpy.run_path(CLI, run_name='__main__')
            exchange.assert_called_once_with('queue', {
                'op': 'search', 'data': '61', 'receipt': True,
                'keys': [pattern.encode().hex() for pattern in patterns],
            })

    def test_send_logs_option_terminator_preserves_literal_patterns(self):
        with (
            patch('sys.argv', [CLI, 'send', 'queue', 'logs', '--', '--receipt', '-x']),
            patch('sys.stdin') as stdin,
            patch('sys.stdout', new_callable=io.StringIO),
            patch('gpu_bridge.sessions.shared.exchange', return_value={'result': [1, 1]}) as exchange,
        ):
            stdin.buffer.read.return_value = b'--receipt -x'
            runpy.run_path(CLI, run_name='__main__')
            exchange.assert_called_once_with('queue', {
                'op': 'search', 'data': b'--receipt -x'.hex(),
                'keys': [b'--receipt'.hex(), b'-x'.hex()],
            })

    def test_watch_reports_one_broker_error_and_exits_without_retry(self):
        with (
            patch('sys.argv', [CLI, 'send', 'queue', 'watch']),
            patch('sys.stdout', new_callable=io.StringIO) as out,
            patch('sys.stderr', new_callable=io.StringIO) as err,
            patch('gpu_bridge.sessions.shared.exchange', return_value={'error': 'busy'}) as exchange,
            patch('time.sleep') as sleep,
        ):
            with self.assertRaises(SystemExit) as error:
                runpy.run_path(CLI, run_name='__main__')
            self.assertEqual(error.exception.code, 1)
            self.assertEqual(json.loads(out.getvalue()), {'error': 'busy'})
            self.assertEqual(err.getvalue(), '')
            exchange.assert_called_once_with('queue', {'status': True})
            sleep.assert_not_called()

    def test_no_enable_switch(self):
        self.invoke('enable', code=2)

    def test_inventory_requires_consent(self):
        self.assertIn('--approved-lab', self.invoke('detect', code=2))

    def test_inventory_summary(self):
        row = Capability('0000:01:00.0', 1, 'synthetic', False, 2**30, 2**28, True)
        with patch('gpu_bridge.devices.inventory.enumerate_gpus', return_value=(row,)) as scan, \
                patch('sys.argv', [CLI, 'detect', '--approved-lab']), \
                patch('sys.stdout', new_callable=io.StringIO) as out:
            runpy.run_path(CLI, run_name='__main__')
            scan.assert_called_once_with(approved=True)
            self.assertEqual(json.loads(out.getvalue()), {'devices': 1, 'gpu_enabled': False,
                                                         'dedicated_devices': 1})
