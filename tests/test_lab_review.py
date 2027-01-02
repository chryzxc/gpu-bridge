"""Regression contracts for guarded socket routing; synthetic only."""
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from concurrent.futures import Future
from contextlib import contextmanager
from time import monotonic
from unittest.mock import Mock, patch

from gpu_bridge.routing.warm import Job, JobFuture, Router, native
from gpu_bridge.sessions.service import supervisor
from gpu_bridge.sessions.shared import Session, serve_listener
from gpu_bridge.sessions.shared_protocol import _valid_receipt, _valid_status
from gpu_bridge.sessions.shared_worker import Worker, _start_child


def sample(gpu=0):
    return dict(at=monotonic(), cpu=90, ram=90, gpu=gpu, free=4 << 30, opportunities=[])


class LabReview(unittest.TestCase):
    def test_batch_acceptance_serializes_with_cancel_and_fault(self):
        class Engine:
            def run(self, jobs):
                return [native(job) for job in jobs]
            def close(self):
                pass

        for ordering in ('cancel-first', 'fault-first', 'accept-first'):
            with self.subTest(ordering=ordering), Session('pocl', approved=True, seconds=10,
                                                            verified_result=True) as session:
                router = session.router
                router.factory = Engine
                real_acceptance = session.worker.acceptance

                @contextmanager
                def acceptance():
                    if ordering == 'cancel-first':
                        session.cancel()
                    elif ordering == 'fault-first':
                        session.worker.abort()
                    with real_acceptance():
                        yield

                router.acceptance = acceptance
                jobs = [Job('sum', b'a' * 65536), Job('sum', b'b' * 65536)]
                group = [(job, JobFuture(), 'fixture', 0) for job in jobs]
                if ordering == 'accept-first':
                    # Future callbacks must run outside the worker state lock;
                    # stop after the first publication cannot split the batch.
                    group[0][1].add_done_callback(lambda future: session.cancel())
                router._process(group)
                for job, future, _, _ in group:
                    self.assertEqual(future.result(1), native(job))
                    self.assertEqual(future.receipt['route'],
                                     'verified' if ordering == 'accept-first' else 'cpu')
                if ordering != 'accept-first':
                    self.assertFalse(router.policy.times)

    def test_spawn_cancellation_denies_child_permission(self):
        worker = Worker('pocl', None, monotonic() + 10, Mock(), 5)
        with patch('gpu_bridge.sessions.shared_worker.mp.get_context') as context:
            parent, child_pipe = Mock(), Mock()
            context.return_value.Pipe.return_value = (parent, child_pipe)
            proc = context.return_value.Process.return_value
            proc.pid = None
            proc.start.side_effect = worker.cancel
            with self.assertRaises(TimeoutError):
                worker.start()
            proc.start.assert_called_once()
            parent.send_bytes.assert_not_called()
            self.assertTrue(worker.cancelled.is_set())

    def test_child_requires_timely_explicit_permission(self):
        for response in ('timeout', 'eof', 'invalid'):
            with self.subTest(response=response):
                pipe, target = Mock(), Mock()
                pipe.poll.return_value = response != 'timeout'
                if response == 'eof':
                    pipe.recv_bytes.side_effect = EOFError()
                else:
                    pipe.recv_bytes.return_value = b'N'
                _start_child(target, pipe, 'pocl', None, monotonic() + 1, None)
                target.assert_not_called()
                pipe.close.assert_called_once()

        pipe, target = Mock(), Mock()
        pipe.poll.return_value = True
        pipe.recv_bytes.return_value = b'G'
        _start_child(target, pipe, 'pocl', None, monotonic() + 1, None)
        target.assert_called_once_with(pipe, 'pocl', None)

        with patch('gpu_bridge.sessions.shared_worker.monotonic', side_effect=(1, 2)):
            pipe, target = Mock(), Mock()
            pipe.poll.return_value = True
            pipe.recv_bytes.return_value = b'G'
            _start_child(target, pipe, 'pocl', None, 2, None)
            target.assert_not_called()
            pipe.close.assert_called_once()

    def test_supervisor_eof_cancels(self):
        with Session('native', seconds=10) as session:
            read_fd, write_fd = os.pipe()
            watch = supervisor(session, read_fd)
            os.close(write_fd)
            self.assertTrue(session.stop.wait(1))
            watch.join(1)
            self.assertFalse(watch.is_alive())

    def test_supervisor_cancels_with_eight_busy_handlers(self):
        with tempfile.TemporaryDirectory() as runtime, socket.socket(socket.AF_UNIX) as listener:
            path = str(Path(runtime) / 'queue')
            listener.bind(path)
            listener.listen(16)
            with Session('native', seconds=10) as session:
                ready = threading.Event()
                lock = threading.Lock()
                futures = []
                def submit(job, source):
                    future = Future()
                    with lock:
                        futures.append(future)
                        if len(futures) == 8:
                            ready.set()
                    return future
                read_fd, write_fd = os.pipe()
                watch = supervisor(session, read_fd)
                with patch.object(session, 'submit', side_effect=submit):
                    thread = threading.Thread(target=serve_listener, args=(session, listener))
                    thread.start()
                    clients = []
                    try:
                        for _ in range(8):
                            client = socket.socket(socket.AF_UNIX)
                            client.connect(path)
                            client.sendall(b'{"op":"sum","data":"01"}\n')
                            clients.append(client)
                        self.assertTrue(ready.wait(3))
                        os.write(write_fd, b'!')
                        self.assertTrue(session.stop.wait(1))
                    finally:
                        for future in futures:
                            future.cancel()
                        for client in clients:
                            client.close()
                        os.close(write_fd)
                        watch.join(2)
                        thread.join(3)
                        self.assertFalse(thread.is_alive())

    def test_fault_during_final_observation_discards_without_training(self):
        fault = threading.Event()
        calls = 0
        def observe():
            nonlocal calls
            calls += 1
            if calls == 3:
                fault.set()
            return sample()
        class Engine:
            def run(self, jobs):
                return [native(j) for j in jobs]
            def check(self):
                if fault.is_set():
                    raise RuntimeError('fault')
            def close(self):
                pass
        with Router(Engine, calibrate=True, retain=True, fault=fault, observe=observe,
                    verified_result=True) as router:
            future = router.submit(Job('sum', b'a' * 65536))
            self.assertEqual(future.result(2), 97 * 65536)
            self.assertEqual((future.receipt['reason'], future.receipt['route']), ('fallback', 'cpu'))
            self.assertFalse(router.policy.times)

    def test_selection_pressure_retires_and_resolves_peers(self):
        calls = 0
        closed = []
        def observe():
            nonlocal calls
            calls += 1
            return sample(90 if calls == 2 else 0)
        class Engine:
            def close(self):
                closed.append(True)
            def run(self, jobs):
                raise AssertionError('retired engine dispatched')
        with Router(Engine, calibrate=True, retain=True, observe=observe) as router:
            router.engine = Engine()
            jobs = [Job('sum', bytes([n]) * 65536) for n in (1, 2)]
            group = [(j, JobFuture(), 'fixture', 0) for j in jobs]
            router._process(group)
            self.assertEqual([f.result(1) for _, f, _, _ in group], [65536, 131072])
            self.assertEqual([f.receipt['reason'] for _, f, _, _ in group], ['fault', 'pressure'])
            self.assertEqual(group[1][1].receipt['stage'], 'pre-dispatch')
            self.assertTrue(router.failed)
            self.assertEqual(len(closed), 1)
            f = router.submit(jobs[0])
            self.assertEqual(f.result(2), 65536)
            self.assertEqual(f.receipt['reason'], 'fault')

    def test_post_dispatch_pressure_receipts_and_status(self):
        calls = 0
        def observe():
            nonlocal calls
            calls += 1
            return sample(90 if calls == 3 else 0)
        class Engine:
            def run(self, jobs):
                return [native(j) for j in jobs]
            def close(self):
                pass
        with Session('pocl', approved=True, seconds=10, observe=observe,
                     verified_result=True) as session:
            session.router.factory = Engine
            job = Job('sum', b'a' * 65536)
            future = session.submit(job)
            result = future.result(2)
            row = dict(future.receipt, backend='pocl')
            self.assertEqual(result, 97 * 65536)
            self.assertEqual((row['reason'], row['fallback'], row['stage']),
                             ('fallback', 'pressure', 'post-dispatch'))
            self.assertTrue(_valid_receipt(job, result, row))
            self.assertFalse(_valid_receipt(job, result, dict(row, stage='before')))
            status = session.status()
            self.assertEqual((status['fallbacks'], status['discarded']), (1, 1))
            self.assertTrue(_valid_status(status))
            self.assertFalse(_valid_status(dict(status, discarded=2)))

    def test_pocl_size_floor_without_observer(self):
        with Router(object, calibrate=True, min_candidate_bytes=65536) as router:
            self.assertEqual(router._reason(Job('sum', bytes(65535))), 'small')
            self.assertEqual(router._reason(Job('sum', bytes(65536))), 'calibration')

    def test_post_dispatch_discard_counts_each_operation_in_batch(self):
        calls = 0
        def observe():
            nonlocal calls
            calls += 1
            return sample(90 if calls == 4 else 0)
        class Engine:
            def run(self, jobs):
                return [native(j) for j in jobs]
            def close(self):
                pass
        jobs = [Job('sum', b'a' * 65536),
                Job('search', b'a' * 65536, keys=(b'aa',))]
        with Session('pocl', approved=True, seconds=10, observe=observe,
                     verified_result=True) as session:
            session.router.factory = Engine
            group = [(job, JobFuture(), 'fixture', 0) for job in jobs]
            session.router._process(group)
            for job, future, _, _ in group:
                result = future.result(1)
                self.assertEqual(result, native(job))
                receipt = dict(future.receipt, backend='pocl')
                self.assertEqual(receipt['stage'], 'post-dispatch')
                self.assertTrue(_valid_receipt(job, result, receipt))
            status = session.status()
            self.assertEqual((status['fallbacks'], status['discarded'], status['vetoed']), (2, 2, 0))
            self.assertTrue(_valid_status(status))
