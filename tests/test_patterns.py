"""Synthetic counters only; no real process scans or persistent user files."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpu_bridge.api import discovery


def frames(n=1, cpu=190, faults=0, wait=0):
    return [{(81000 + j, 1): (i, i * cpu, 0, i * faults, i * wait)
             for j in range(n)} for i in range(5)]


class Patterns(unittest.TestCase):
    def test_group_before_display_limit(self):
        report = discovery.summarize(frames(23), 100)
        self.assertEqual(len(report['opportunities']), 1)
        row = report['opportunities'][0]
        self.assertEqual(row['processes'], 23)
        self.assertEqual(row['classification'], 'user-cpu')
        self.assertEqual(row['prior_runs'], 0)
        self.assertNotIn('81000', json.dumps(report))
        self.assertEqual(row['eligibility'], 'unknown')

    def test_pressure_signals(self):
        for cpu, faults, wait, expected in [(0, 0, 60, 'block-delay'),
                                          (0, 2000, 0, 'page-faults'),
                                          (90, 0, 60, 'mixed'), (90, 2000, 0, 'mixed')]:
            result = discovery.summarize(frames(1, cpu, faults, wait), 100)
            self.assertEqual(result['opportunities'][0]['classification'], expected)
        self.assertEqual(discovery.summarize(frames(cpu=0), 100)['opportunities'], [])

    def test_kernel_share_at_exact_half_across_windows(self):
        # 8/100 + 47/100 rounds below 0.55 despite the exact tick tie.
        for system, expected in [(55, 'kernel-cpu'), (54, 'user-cpu')]:
            samples = [{(81000, 1): counters} for counters in
                       [(0, 0, 0), (1, 47, 8), (2, 110 - system, system)]]
            row = discovery.summarize(samples, 100)['opportunities'][0]
            self.assertEqual(row['classification'], expected)
            self.assertEqual(row['cpu_seconds'], 1.1)

    def test_baseline_is_median_of_prior_runs_only(self):
        from gpu_bridge.api.patterns import learn
        with tempfile.TemporaryDirectory() as home:
            state = Path(home) / 'state'
            for cpu in (400, 200, 250, 900):
                report = discovery.summarize(frames(cpu=cpu), 100)
                learn(report, state)
            row = report['opportunities'][0]
            self.assertEqual(row['prior_runs'], 3)
            self.assertEqual(row['baseline_cores'], 2.5)

    def test_empty_scans_evict_old_evidence(self):
        from gpu_bridge.api.patterns import learn
        with tempfile.TemporaryDirectory() as home:
            state = Path(home) / 'state'
            learn(discovery.summarize(frames(), 100), state)
            for _ in range(32):
                learn(discovery.summarize([{}, {}], 100), state)
            self.assertEqual(json.loads((state / 'history.json').read_text()), [{}] * 32)
            report = discovery.summarize(frames(), 100)
            learn(report, state)
            row = report['opportunities'][0]
            self.assertEqual(row['prior_runs'], 0)
            self.assertIsNone(row['baseline_cores'])

    def test_duplicate_fingerprints_rejected_without_rewriting(self):
        from gpu_bridge.api.patterns import learn
        with tempfile.TemporaryDirectory() as home:
            state = Path(home)
            target = state / 'history.json'
            raw = '[{"v1:user-cpu:wide":2,"v1:user-cpu:wide":3}]'
            target.write_text(raw)
            target.chmod(0o600)
            with self.assertRaises(ValueError):
                learn(discovery.summarize(frames(), 100), state)
            self.assertEqual(target.read_text(), raw)

    def test_locked_or_insecure_store_is_not_overwritten(self):
        import fcntl
        import os
        from gpu_bridge.api.patterns import learn
        with tempfile.TemporaryDirectory() as home:
            state = Path(home) / 'state'
            report = discovery.summarize(frames(), 100)
            learn(report, state)
            target = state / 'history.json'
            original = target.read_bytes()
            fd = os.open(state, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    learn(report, state)
                self.assertEqual(target.read_bytes(), original)
            finally:
                os.close(fd)
            for path, mode in [(state, 0o750), (target, 0o640)]:
                with self.subTest(path=path):
                    path.chmod(mode)
                    with self.assertRaises(ValueError):
                        learn(report, state)
                    self.assertEqual(target.read_bytes(), original)
                    path.chmod(mode & 0o700)

    def test_history_counts_runs_not_processes(self):
        from gpu_bridge.api.patterns import learn
        with tempfile.TemporaryDirectory() as home:
            directory = Path(home) / 'state'
            for prior in range(35):
                report = discovery.summarize(frames(2), 100)
                learn(report, directory)
                row = report['opportunities'][0]
                self.assertEqual(row['prior_runs'], min(32, prior))
                if prior:
                    self.assertAlmostEqual(row['baseline_cores'], 1.9)
            self.assertEqual(row['confidence'], 'high')
            self.assertFalse(report['offload_enabled'])
            self.assertNotIn('81000', (directory / 'history.json').read_text())

    def test_corrupt_or_linked_history_is_not_overwritten(self):
        from gpu_bridge.api.patterns import learn
        with tempfile.TemporaryDirectory() as home:
            state = Path(home) / 'state'
            state.mkdir(mode=0o700)
            target = state / 'history.json'
            target.write_text('invalid')
            target.chmod(0o600)
            with self.assertRaises(ValueError):
                learn(discovery.summarize(frames(), 100), state)
            self.assertEqual(target.read_text(), 'invalid')
            link = Path(home) / 'link'
            link.symlink_to(state)
            with self.assertRaises(OSError):
                learn(discovery.summarize(frames(), 100), link)

    def test_partial_scan_does_not_train(self):
        with patch.object(discovery, 'snapshot', side_effect=[(f, True) for f in frames()]), \
                patch.object(discovery, 'sleep'), patch.object(discovery.os, 'sysconf', return_value=100), \
                patch('gpu_bridge.api.patterns.learn') as save:
            report = discovery.observe(4, learn=True)
        save.assert_not_called()
        self.assertEqual(report['learning'], 'skipped-truncated')
