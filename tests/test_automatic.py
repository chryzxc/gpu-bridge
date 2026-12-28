"""Synthetic CPU contracts for automatic session selection."""
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from gpu_bridge.routing.warm import Job


class Automatic(unittest.TestCase):
    def test_inherited_session_and_native_override(self):
        with subprocess.Popen([sys.executable, '-B', 'gpu-bridge', 'session',
                               '--seconds', '10'], stdout=subprocess.PIPE) as server:
            try:
                assert server.stdout is not None
                path = json.loads(server.stdout.readline())['socket']
                data = json.dumps({'op': 'sum', 'data': '01' * 65536}).encode()
                for flags, route in (([], 'session'), (['--backend', 'native'], 'native')):
                    row = json.loads(subprocess.check_output(
                        [sys.executable, '-B', 'gpu-bridge', 'run', *flags], input=data,
                        env={**os.environ, 'GPU_BRIDGE_SESSION': path}, timeout=5))
                    self.assertEqual(row['results'], [65536])
                    self.assertEqual(row['route'], route)
            finally:
                server.terminate()
                server.wait(timeout=3)

    def test_peer_mismatch_sends_no_bytes(self):
        import struct
        from gpu_bridge.sessions.shared import exchange
        from time import monotonic

        with patch('gpu_bridge.sessions.shared.socket.socket') as factory:
            sock = factory.return_value.__enter__.return_value
            sock.getsockopt.return_value = struct.pack('3i', 1, int(os.geteuid() == 0), 1)
            with self.assertRaises(PermissionError):
                exchange('/unused', {'status': True}, deadline=monotonic() + 1)
            sock.sendall.assert_not_called()

    def test_invalid_session_keeps_data_local(self):
        from gpu_bridge.routing.automatic import route
        with patch('gpu_bridge.routing.automatic.exchange') as send:
            self.assertEqual(route(((Job('sum', bytes(65536)),),), 'relative')['route'], 'native')
            send.assert_not_called()

    def test_budget_shortcuts_and_error_cutoff(self):
        from gpu_bridge.routing.automatic import route
        data = bytes(65536)
        job = Job('sum', data)
        groups = ((Job('diff', data, data), Job('sum', b'a'), job, job), (job, job, job))
        with patch('gpu_bridge.routing.automatic.trusted', return_value=True), \
             patch('gpu_bridge.routing.automatic.exchange') as send:
            send.return_value = {'error': 'busy'}
            row = route(groups, '/unused')
            self.assertEqual(row['results'], [0, 97, 0, 0, 0, 0, 0])
            self.assertTrue(row['fallback'])
            self.assertEqual(send.call_count, 1)
            send.reset_mock()
            send.return_value = {'result': 0, 'receipt': {'reason': 'native-only'}}
            row = route(groups, '/unused')
            self.assertEqual(row['route'], 'mixed')
            self.assertEqual(send.call_count, 4)
