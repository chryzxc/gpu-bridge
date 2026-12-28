"""Exercise the real worker process without installing units or accessing hardware."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

from gpu_bridge.sessions.shared import exchange

MODULE = 'gpu_bridge.sessions.service'
# Model the socket manager: keep the listener across worker exits.
ACTIVATE = """
import os, sys
os.dup2(int(sys.argv[1]), 3)
os.set_inheritable(3, True)
os.environ.update(LISTEN_PID=str(os.getpid()), LISTEN_FDS='1')
os.execv(sys.executable, [sys.executable, '-B', '-m', sys.argv[2]])
"""


class Service(unittest.TestCase):
    def test_activation_reuse_and_fallback(self):
        with tempfile.TemporaryDirectory() as runtime:
            path = Path(runtime) / 'gpu-bridge' / 'queue'
            path.parent.mkdir(mode=0o700)
            env = dict(os.environ, XDG_RUNTIME_DIR=runtime, GPU_BRIDGE_SESSION=str(path))
            data = json.dumps({'op': 'sum', 'data': '01' * 65536}).encode()

            def run():
                return json.loads(subprocess.check_output(
                    [sys.executable, '-B', '-m', 'gpu_bridge', 'run'],
                    env=env, input=data, timeout=5))

            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind(str(path))
                path.chmod(0o600)
                listener.listen(8)
                fd = listener.fileno()
                for _ in range(2):
                    with subprocess.Popen([sys.executable, '-B', '-c', ACTIVATE, str(fd), MODULE],
                                          pass_fds=(fd,), env=env) as worker:
                        try:
                            status = exchange(str(path), {'status': True})
                            self.assertEqual(status['backend'], 'native')
                            row = run()
                            self.assertEqual(row['results'], [65536])
                            self.assertEqual(row['route'], 'session')
                            self.assertEqual(row['receipts'][0]['backend'], 'native')
                            self.assertTrue(exchange(str(path), {'stop': True})['stopping'])
                            self.assertEqual(worker.wait(timeout=4), 0)
                        finally:
                            if worker.poll() is None:
                                worker.kill()
            row = run()
            self.assertEqual(row['route'], 'native')
            self.assertTrue(row['fallback'])
            self.assertEqual(row['results'], [65536])

    def test_no_activation_refused(self):
        p = subprocess.run([sys.executable, '-B', '-m', MODULE], capture_output=True,
                           env=dict(os.environ, LISTEN_PID='0'), timeout=5)
        self.assertEqual(p.returncode, 2)
        self.assertNotIn(b'Traceback', p.stderr)
