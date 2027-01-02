"""Hosted-only synthetic socket contracts; never accesses a physical device."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from time import monotonic
from unittest.mock import patch

from gpu_bridge.sessions.shared import Session, exchange, serve_listener
from tests.test_service import ACTIVATE


def wrong_child(pipe, backend, slot):
    pipe.send('ready')
    while (jobs := pipe.recv()) is not None:
        pipe.send(([0] * len(jobs), 0, 0))


class LabSocket(unittest.TestCase):
    def test_pocl_socket_real_kernel_and_fallback(self):
        with tempfile.TemporaryDirectory() as runtime:
            path = Path(runtime) / 'gpu-bridge' / 'queue'
            path.parent.mkdir(mode=0o700)
            env = dict(os.environ, XDG_RUNTIME_DIR=runtime)
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind(str(path))
                path.chmod(0o600)
                listener.listen(8)
                fd = listener.fileno()
                read_fd, write_fd = os.pipe()
                activate = ACTIVATE.replace("os.dup2(int(sys.argv[1]), 3)",
                    "a, b = os.dup(int(sys.argv[1])), os.dup(int(sys.argv[3]))\n"
                    "os.dup2(a, 3)\nos.dup2(b, 4)\nos.set_inheritable(4, True)")
                activate = activate.replace("[sys.executable, '-B', '-m', sys.argv[2]]", "[sys.executable, '-B', '-m', sys.argv[2], '--backend', 'pocl', '--approved-lab']")
                with subprocess.Popen([sys.executable, '-B', '-c', activate, str(fd),
                                       'gpu_bridge.sessions.lab_service', str(read_fd)],
                                      pass_fds=(fd, read_fd), env=env) as worker:
                    os.close(read_fd)
                    try:
                        small = exchange(str(path), {'op': 'sum', 'data': '01' * 65535,
                                                     'receipt': True})
                        self.assertEqual(small['result'], 65535)
                        self.assertEqual((small['receipt']['route'], small['receipt']['reason']),
                                         ('cpu', 'small'))
                        self.assertEqual(exchange(str(path), {'status': True})['starts'], 0)
                        request = {'op': 'search', 'data': '61' * 65536,
                                   'keys': ['6161'], 'receipt': True}
                        row = exchange(str(path), request)
                        self.assertEqual(row['result'], [65535])
                        self.assertEqual(row['receipt']['backend'], 'pocl')
                        self.assertEqual(row['receipt']['route'], 'verified')
                        self.assertEqual(row['receipt']['reason'], 'calibration')
                        status = exchange(str(path), {'status': True})
                        self.assertGreater(status['launches'], 0)
                        self.assertEqual(status['verified'], 1)
                        exchange(str(path), {'stop': True})
                        self.assertEqual(worker.wait(timeout=4), 0)
                    finally:
                        os.close(write_fd)
                        if worker.poll() is None:
                            worker.kill()
                            worker.wait(timeout=4)

    def test_pressure_veto_and_failed_worker_receipts_over_socket(self):
        for mode in ('pressure', 'failed'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as runtime:
                path = Path(runtime) / 'queue'
                def observe():
                    return dict(at=monotonic(), cpu=90, ram=90, gpu=90 if mode == 'pressure' else 0,
                                free=4 << 30, opportunities=[])
                with socket.socket(socket.AF_UNIX) as listener:
                    listener.bind(str(path))
                    listener.listen(8)
                    with Session('pocl', approved=True, seconds=10, observe=observe,
                                 verified_result=True) as session:
                        with patch.object(session.worker, 'start', side_effect=RuntimeError('synthetic')) as start:
                            thread = threading.Thread(target=serve_listener, args=(session, listener))
                            thread.start()
                            try:
                                row = exchange(str(path), {'op': 'sum', 'data': '01' * 65536, 'receipt': True})
                                self.assertEqual(row['result'], 65536)
                                self.assertEqual(row['receipt']['route'], 'cpu')
                                self.assertEqual(row['receipt']['reason'], mode if mode == 'pressure' else 'fallback')
                                self.assertEqual(start.call_count, int(mode == 'failed'))
                                status = exchange(str(path), {'status': True})
                                self.assertEqual(status['verified'], 0)
                                self.assertEqual(status['fallbacks'], int(mode == 'failed'))
                            finally:
                                session.cancel()
                                thread.join(2)
                                self.assertFalse(thread.is_alive())

    def test_no_opt_in(self):
        p = subprocess.run([sys.executable, '-B', '-m', 'gpu_bridge.sessions.lab_service',
                            '--backend', 'pocl'], capture_output=True, timeout=5)
        self.assertNotEqual(p.returncode, 0)

    def test_mismatch_over_socket_is_cpu_fallback(self):
        with tempfile.TemporaryDirectory() as runtime:
            path = Path(runtime) / 'queue'
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind(str(path))
                listener.listen(8)
                with Session('pocl', approved=True, seconds=10, target=wrong_child,
                             verified_result=True) as session:
                    thread = threading.Thread(target=serve_listener, args=(session, listener))
                    thread.start()
                    try:
                        row = exchange(str(path), {'op': 'sum', 'data': '01' * 65536,
                                                   'receipt': True})
                        self.assertEqual(row['result'], 65536)
                        self.assertEqual(row['receipt']['route'], 'cpu')
                        self.assertEqual(row['receipt']['reason'], 'fallback')
                        self.assertTrue(exchange(str(path), {'status': True})['failed'])
                    finally:
                        session.cancel()
                        thread.join(2)
                        self.assertFalse(thread.is_alive())
