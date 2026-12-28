import random
import time
import unittest
from threading import Event, Timer
from unittest.mock import Mock, mock_open, patch

from gpu_bridge.compute import candidate
from gpu_bridge.compute.candidate import Batch, Profile, execute, native, prefer_device, trial
from gpu_bridge.compute.resident import PoCL


def hung(data, keys):
    time.sleep(10)


def broken(data, keys):
    raise RuntimeError('initialization failed')


def wrong(data, keys):
    return [0] * len(keys)


def exit_after_result(data, keys):
    import os
    from multiprocessing.util import Finalize
    Finalize(None, os._exit, args=(7,), exitpriority=10)
    return [2]


class Candidate(unittest.TestCase):
    def test_setup_can_consume_worker_budget_without_spawning(self):
        with patch('gpu_bridge.compute.candidate.mp.get_context') as context, patch('gpu_bridge.compute.candidate.monotonic', return_value=10) as clock:
            ctx = context.return_value
            ctx.Pipe.return_value = (Mock(), Mock())
            child = Mock(pid=None)

            def setup(**kwargs):
                clock.return_value = 11
                return child

            ctx.Process.side_effect = setup
            self.assertEqual(execute(b'aaa', (b'aa',), trial_mode=True,
                                     worker_limit=1, timeout=3), ([2], 'retry'))
            child.start.assert_not_called()
            child.close.assert_called_once()
            for pipe in ctx.Pipe.return_value:
                pipe.close.assert_called_once()

    def test_delayed_child_does_not_enter_worker(self):
        sender, worker = Mock(), Mock()
        with patch('gpu_bridge.compute.candidate.monotonic', return_value=11):
            candidate._child(sender, worker, (), 11)
        worker.assert_not_called()
        sender.send.assert_called_once_with(None)
        sender.close.assert_called_once()

    def test_spawn_can_outlive_the_prelaunch_read_before_deadline(self):
        from gpu_bridge.devices.lab_guard import Limits, Sample

        policy = Limits('fixture', 65, .25, 65536, 2 << 30, 4)
        with (patch('gpu_bridge.compute.candidate.mp.get_context') as context,
              patch('gpu_bridge.compute.candidate.monotonic', return_value=10) as clock):
            ctx = context.return_value
            receiver, sender, worker = Mock(), Mock(), Mock()
            ctx.Pipe.return_value = (receiver, sender)
            child = ctx.Process.return_value
            child.pid = None

            def slow_spawn():
                # Simulate child entry before the parent can refresh the guard.
                clock.return_value = 10.3
                spec = ctx.Process.call_args.kwargs
                spec['target'](*spec['args'])
                raise OSError('stop after entry')

            child.start.side_effect = slow_spawn
            with (patch('gpu_bridge.compute.candidate._bound', worker), self.assertRaisesRegex(OSError, 'stop after entry')):
                candidate.lab_trial(b'a', (b'a',), factory=None, limits=policy, approved=True,
                                    read_sample=lambda: Sample('fixture', 10, 40, 3 << 30))
            worker.assert_not_called()
            sender.send.assert_called_once_with(None)

    def test_parent_heartbeats_cannot_refresh_the_spawned_snapshot(self):
        from copy import deepcopy
        from gpu_bridge.devices.lab_guard import Guard, Limits, Sample

        policy = Limits('fixture', 65, .25, 65536, 2 << 30, 4)
        parent = Guard(policy, opted_in=True)
        initial = Sample('fixture', 10, 40, 3 << 30)
        parent.start(initial, 10, policy.budget)
        parent.check(initial, 10, before_start=True)
        child = deepcopy(parent)

        parent.check(Sample('fixture', 10.25, 40, 3 << 30), 10.25)
        self.assertFalse(parent.permits_launch(10.25))
        self.assertTrue(child.permits_launch(10.25))
        parent.check(Sample('fixture', 10.375, 40, 3 << 30), 10.375)
        sender, worker = Mock(), Mock()
        with patch('gpu_bridge.compute.candidate.monotonic', return_value=10.375):
            candidate._child(sender, worker, (), 11, child)
        worker.assert_not_called()
        sender.send.assert_called_once_with(None)
        sender.close.assert_called_once()

    def test_failed_release_invalidates_counts_but_drains_other_buffers(self):
        from gpu_bridge.compute.resident import Search
        from gpu_bridge.compute.warm_cl import Engine
        for warm in (False, True):
            with self.subTest(warm=warm):
                device = Mock(errors=(RuntimeError,))
                search = Search(device)
                first, second = Mock(), Mock()
                first.release.side_effect = RuntimeError('lost buffer')
                search.cache.update({b'a': (first, 1), b'b': (second, 1)})
                search.used = 2
                search.many = Mock(return_value=[1])
                if warm:
                    engine = Engine(device)
                    engine.search = search
                    with self.assertRaises(RuntimeError):
                        engine.close()
                    device.queue.finish.assert_called_once()
                else:
                    with (patch('gpu_bridge.compute.candidate.PoCL'), patch('gpu_bridge.compute.candidate.Batch', return_value=search),
                          self.assertRaises(RuntimeError)):
                        candidate._batch(b'a', (b'a',))
                    search.many.assert_called_once()
                first.release.assert_called_once()
                second.release.assert_called_once()
                self.assertTrue(search.disabled)
                self.assertEqual(search.used, 0)

    def test_verified_search_owns_its_counts(self):
        counts = [2]
        with patch('gpu_bridge.compute.candidate.isolated', return_value=counts):
            result, status = execute(b'aaa', (b'aa',), trial_mode=True)
        self.assertEqual((result, status), ([2], 'verified'))
        result.clear()
        self.assertEqual(counts, [2])

    def test_abnormal_shutdown_discards_matching_result(self):
        result = execute(b'aaa', (b'aa',), trial_mode=True, worker=exit_after_result)
        self.assertEqual(result, ([2], 'retry'))

    def test_multi_block_readback(self):
        device = PoCL()
        engine = Batch(device, block=4096, budget=32768)
        self.addCleanup(engine.clear, strict=True)
        # Two full blocks and a one-byte tail. Include crossing matches,
        # overlaps, duplicates and lanes with no work on the last block.
        data = b'a' * 8193
        keys = (b'a', b'aa', b'a' * 32, b'b', b'aa')
        expected = [8193, 8192, 8162, 0, 8192]
        with patch.object(device.cl, 'enqueue_copy', wraps=device.cl.enqueue_copy) as copy:
            self.assertEqual(engine.many(data, keys), expected)
            self.assertEqual(engine.launches, 3)
            self.assertEqual(copy.call_count, 1)
            self.assertEqual(engine.transfers, engine.uploads + 2)
            uploads, moved = engine.uploads, engine.moved
            self.assertEqual(engine.many(data, keys[::-1]), expected[::-1])
            self.assertEqual(engine.uploads, uploads)
            self.assertEqual(engine.moved - moved, len(keys) * (33 + 3 * 128 * 4))
            self.assertEqual(copy.call_count, 2)
            self.assertEqual(engine.many(b'', keys), [0] * len(keys))
            self.assertEqual(copy.call_count, 2)
        self.assertLessEqual(engine.peak, engine.budget)

    def test_readback_preserves_reusable_working_set(self):
        # Two distinct inputs fit with one result row, but not with two.
        data = b'a' * 4096 + b'b' * 4096
        budget = len(data) + 31 + 33 + 128 * 4
        engine = Batch(PoCL(), block=4096, budget=budget)
        self.addCleanup(engine.clear, strict=True)
        for key, count in ((b'ab', 1), (b'bb', 4095)):
            self.assertEqual(engine.many(data, (key,)), [count])
            self.assertEqual(engine.uploads, 2)
            self.assertEqual(engine.evictions, 0)
            self.assertLessEqual(engine.peak, budget)

    def test_partial_readback_and_single_row_budget(self):
        device = PoCL()
        for budget, sizes in ((32768, [4, 1]), (4700, [1] * 5)):
            with self.subTest(budget=budget):
                engine = Batch(device, block=4096, budget=budget)
                self.addCleanup(engine.clear, strict=True)
                with patch.object(device.cl, 'enqueue_copy', wraps=device.cl.enqueue_copy) as copy:
                    self.assertEqual(engine.many(b'x' * 16385, (b'xx',)), [16384])
                    self.assertEqual([c.args[1].nbytes for c in copy.call_args_list],
                                     [n * 128 * 4 for n in sizes])
                self.assertEqual(engine.launches, 5)
                self.assertLessEqual(engine.peak, budget)

    def test_batch(self):
        engine = Batch(PoCL(), block=4096, budget=32768)
        self.addCleanup(engine.clear)
        data = random.Random(11).randbytes(17000) + b'aaaaa'
        keys = (b'aa', data[4095:4104], b'a', b'aa', data[-32:])
        oracle = [sum(data.startswith(k, i) for i in range(len(data))) for k in keys]
        self.assertEqual(engine.many(data, keys), oracle)
        uploads = engine.uploads
        self.assertGreater(uploads, 0)
        self.assertEqual(engine.many(data, keys[::-1]), oracle[::-1])
        self.assertEqual(engine.uploads, uploads)
        self.assertEqual(engine.many(b'a', (b'aa',)), [0])
        self.assertLessEqual(engine.peak, engine.budget)
        for bad in [(), (b'',), (b'a'*33,), (b'x',)*17]:
            with self.assertRaises(ValueError):
                engine.many(data, bad)

    def test_policy(self):
        good = Profile(10, 7, 12, 11, 20)
        self.assertTrue(prefer_device(good, 1, 0.5))
        for profile, psi, age in [(None, 1, 0), (good, None, 0), (good, 1, 3),
                                  (good, 11, 0), (good, 0, float('nan')),
                                  (Profile(10, 9, 12, 11, 20), 0, 0),
                                  (Profile(10, 7, 12, 15, 20), 0, 0)]:
            self.assertFalse(prefer_device(profile, psi, age))
        self.assertEqual(execute(b'aaa', (b'aa',)), ([2], 'native'))

    def test_profile_scope(self):
        from dataclasses import replace
        keys = (b'a',)
        good = Profile(10, 7, 12, 11, 20, candidate.workload_id(b'a', keys),
                       'pocl-cpu-v1', time.monotonic())
        with patch('gpu_bridge.compute.candidate.isolated', return_value=[1]) as worker:
            for bad in (replace(good, measured=good.measured-61), replace(good, backend='other'),
                        replace(good, workload=candidate.workload_id(b'b', keys))):
                self.assertEqual(execute(b'a', keys, profile=bad, psi=1, age=0)[1], 'native')
            worker.assert_not_called()
            self.assertEqual(execute(b'a', keys, profile=good, psi=1, age=0)[1], 'verified')

    def test_worker(self):
        for target in (broken, wrong, hung):
            with patch('gpu_bridge.compute.candidate.native', wraps=native) as fallback:
                result = execute(b'aaa', (b'aa',), trial_mode=True, worker=target,
                                 worker_limit=0.4 if target is hung else 4, timeout=6)
                self.assertEqual(result, ([2], 'retry'))
                fallback.assert_called_once()
        self.assertEqual(execute(b'aaa', (b'aa',), trial_mode=True, worker_limit=16,
                                 timeout=20), ([2], 'verified'))

    def test_interrupt(self):
        event = Event()
        timer = Timer(0.1, event.set)
        timer.start()
        try:
            with self.assertRaises(InterruptedError):
                execute(b'abc', (b'a',), trial_mode=True, worker=hung, cancel=event)
        finally:
            timer.join()
        with self.assertRaises(TimeoutError):
            execute(b'abc', (b'a',), trial_mode=True, worker=hung, timeout=0.1)

    def test_peak_rss_proc_status(self):
        with patch("builtins.open", mock_open(read_data="Name:\ttest\nVmHWM:\t1234 kB\n")):
            self.assertEqual(candidate.peak_rss_kib(), 1234)
        for status in ("Name:\ttest\n", "VmHWM:\tbad kB\n", "VmHWM:\t-1 kB\n"):
            with patch("builtins.open", mock_open(read_data=status)):
                self.assertIsNone(candidate.peak_rss_kib())
        with patch("builtins.open", side_effect=OSError):
            self.assertIsNone(candidate.peak_rss_kib())

    def test_benchmark(self):
        result = trial()
        for path in ('native', 'cold', 'warm'):
            row = result[path]
            self.assertGreater(row['rss_kib'], 0)
            self.assertGreaterEqual(row['p95_ms'], row['median_ms'])
            print('METRIC', path, row)
        self.assertEqual(result['warm']['uploads'], 0)
        self.assertGreater(result['cold']['uploads'], 0)


class FixtureDevice(PoCL):
    def __init__(self, identity):
        super().__init__()
        self.identity = 'fixture'

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.queue.finish()


class Rehearsal(unittest.TestCase):
    def test_direct_trial_rejects_unsafe_policy_and_unbounded_input_before_reading(self):
        from dataclasses import replace
        from gpu_bridge.devices.lab_guard import Limits

        policy = Limits('fixture', 65, .5, 65536, 2 << 30, 4)
        sample = Mock()
        with patch('gpu_bridge.compute.candidate.isolated') as dispatch:
            for limits, size in ((replace(policy, duration=5), 1), (replace(policy, reserve=64), 1),
                                 (policy, 0), (policy, (1 << 20) + 1)):
                with self.subTest(policy=limits, size=size), self.assertRaises(ValueError):
                    candidate.lab_trial(b'a' * size, (b'a',), factory=FixtureDevice,
                                        limits=limits, read_sample=sample, approved=True)
            sample.assert_not_called()
            dispatch.assert_not_called()

    def test_supervision(self):
        from gpu_bridge.compute.candidate import lab_trial
        from gpu_bridge.devices.lab_guard import Limits, Sample
        args = dict(factory=FixtureDevice, limits=Limits('fixture', 60, .5, 65536, 2 << 30, 4),
                    read_sample=lambda: Sample('fixture', time.monotonic(), 30, 3 << 30))
        with self.assertRaises(PermissionError):
            lab_trial(b'abc', (b'abc',), **args)
        self.assertEqual(lab_trial(b'abcabc', (b'abc',), approved=True, **args),
                         ([2], 'verified'))
