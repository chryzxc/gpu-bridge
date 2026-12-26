"""Synthetic cancellation and deadline contracts, without a device or child."""

import unittest
from concurrent.futures import Future, TimeoutError as FutureTimeout, wait
from threading import BoundedSemaphore, Event
from time import monotonic
from unittest.mock import Mock, patch

from shared import exchange, handle
from shared_worker import Worker
from warm import MAX, Job, Router


class Boundaries(unittest.TestCase):
    def test_drained_cancellation_notifies_waiters_without_computing(self):
        ready = Event()

        class Paused(Router):
            def _serve(self):
                ready.wait(2)
                super()._serve()

        with Paused(batch_wait_ms=0) as router, patch("warm.native", return_value=98) as work:
            dropped = router.submit(Job("sum", b"a"))
            self.assertTrue(dropped.cancel())
            kept = router.submit(Job("sum", b"b"))
            ready.set()
            self.assertEqual(kept.result(2), 98)
            self.assertEqual(wait([dropped, kept], timeout=0).not_done, set())
            work.assert_called_once_with(Job("sum", b"b"))
            self.assertEqual(len(router.history), 1)

    def test_future_timeout_cancels_queued_or_stops_running_work(self):
        for running in (False, True):
            with self.subTest(running=running):
                session, future = Mock(), Future()
                if running:
                    future.set_running_or_notify_cancel()
                session.submit.return_value = future
                conn = self.connection()
                slots = BoundedSemaphore(1)
                slots.acquire()
                with patch.object(future, "result", side_effect=FutureTimeout):
                    handle(conn, session, slots)
                self.assertTrue(slots.acquire(False))
                self.assertEqual(session.cancel.called, running)
                self.assertEqual(future.cancelled(), not running)
                self.assertIn(b"error", conn.sendall.call_args.args[0])

    def connection(self):
        conn = Mock()
        conn.__enter__ = Mock(return_value=conn)
        conn.__exit__ = Mock(return_value=False)
        conn.gettimeout.return_value = 1
        conn.recv.return_value = b'{"op":"sum","data":"61"}\n'
        return conn

    def test_response_does_not_inherit_last_read_timeout(self):
        conn = self.connection()
        slots = BoundedSemaphore(1)
        slots.acquire()
        session = Mock()
        session.submit.return_value.result.return_value = 97
        with patch("shared.monotonic", side_effect=[10, 10.99]):
            handle(conn, session, slots)
        self.assertEqual(conn.settimeout.call_args.args, (1,))
        self.assertIn(b'"result"', conn.sendall.call_args.args[0])

    def test_client_connect_and_send_share_reply_deadline(self):
        with patch("shared.socket.socket") as create, patch(
            "shared.monotonic", side_effect=[10, 10, 20, 22.1]
        ):
            sock = create.return_value.__enter__.return_value
            with self.assertRaises(TimeoutError):
                exchange("queue", {"status": True})
            self.assertEqual(sock.settimeout.call_args.args, (2,))
            sock.recv.assert_not_called()

    def test_oversized_frame_does_not_open_a_connection(self):
        with patch("shared.socket.socket") as create:
            with self.assertRaises(ValueError):
                exchange("queue", {"data": "a" * (4 * MAX + 4096)})
            create.assert_not_called()

    def worker(self):
        worker = Worker("gpu", None, monotonic() + 4, None, 2)
        worker.process = Mock(pid=1)
        worker.pipe = Mock()
        worker.sample_at = monotonic()
        return worker

    def test_known_child_exit_blocks_debit_and_send(self):
        worker = self.worker()
        worker.process.is_alive.return_value = False
        before = worker.budget.remaining()
        with self.assertRaises(RuntimeError):
            worker.run([Job("sum", b"a")])
        self.assertEqual(worker.budget.remaining(), before)
        self.assertTrue(worker.fault.is_set())
        worker.pipe.send.assert_not_called()

    def test_child_exit_seen_with_reply_discards_value_without_refund(self):
        worker = self.worker()
        worker.process.is_alive.return_value = True

        def reply():
            worker.process.is_alive.return_value = False
            return [97], 0, 0

        worker.pipe.recv.side_effect = reply
        with self.assertRaises(RuntimeError):
            worker.run([Job("sum", b"a")])
        self.assertEqual(worker.budget.remaining()["groups_left"], 15)
        self.assertTrue(worker.fault.is_set())
