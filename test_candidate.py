import random
import time
import unittest
from threading import Event, Timer
from unittest.mock import mock_open, patch

import candidate
from candidate import Batch, Profile, execute, native, prefer_device, trial
from resident import PoCL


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
    def test_abnormal_shutdown_discards_matching_result(self):
        result = execute(b'aaa', (b'aa',), trial_mode=True, worker=exit_after_result)
        self.assertEqual(result, ([2], 'retry'))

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
        with patch('candidate.isolated', return_value=[1]) as worker:
            for bad in (replace(good, measured=good.measured-61), replace(good, backend='other'),
                        replace(good, workload=candidate.workload_id(b'b', keys))):
                self.assertEqual(execute(b'a', keys, profile=bad, psi=1, age=0)[1], 'native')
            worker.assert_not_called()
            self.assertEqual(execute(b'a', keys, profile=good, psi=1, age=0)[1], 'verified')

    def test_worker(self):
        for target in (broken, wrong, hung):
            with patch('candidate.native', wraps=native) as fallback:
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
    def test_supervision(self):
        from candidate import lab_trial
        from lab_guard import Limits, Sample
        args = dict(factory=FixtureDevice, limits=Limits('fixture', 60, 2, 65536, 64, 20),
                    read_sample=lambda: Sample('fixture', time.monotonic(), 30, 131072))
        with self.assertRaises(PermissionError):
            lab_trial(b'abc', (b'abc',), **args)
        self.assertEqual(lab_trial(b'abcabc', (b'abc',), approved=True, **args),
                         ([2], 'verified'))
