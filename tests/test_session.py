import unittest
from contextlib import contextmanager
from time import monotonic
from unittest.mock import patch

from gpu_bridge.devices import lab_linux
from gpu_bridge.devices.lab_guard import Limits, Sample
from gpu_bridge.compute.resident import PoCL


@contextmanager
def cpu(slot):
    class Fixture(PoCL):
        identity = slot
    device = Fixture()
    yield device


JOBS = ((b'aaaa', (b'aa', b'x')), (b'aba', (b'a',)), (b'aaaa', (b'a',)))
LIMITS = Limits('0000:12:01.0', 65, .5, 32768, 2 << 30, 4)


class Sessions(unittest.TestCase):
    def test_reuse(self):
        from gpu_bridge.compute.search_session import run
        rows, status, stats = run((JOBS[:2], JOBS[2:]), factory=cpu, limits=LIMITS,
                                  approved=True, sample=lambda: Sample(
                                      LIMITS.device, monotonic(), 30, 4 << 30))
        self.assertEqual(status, 'verified')
        self.assertEqual(rows, [[[3, 0], [2]], [[4]]])
        self.assertEqual(stats, {'uploads': 2, 'launches': 3})

    def test_gate(self):
        with patch.object(lab_linux, 'resolve') as resolve:
            with self.assertRaises(PermissionError):
                lab_linux.run_batches((JOBS,), limits=LIMITS)
            with self.assertRaises(ValueError):
                lab_linux.run_batches((JOBS, ()), limits=LIMITS, approved=True)
            resolve.assert_not_called()
            resolve.side_effect = OSError()
            self.assertEqual(lab_linux.run_batches((JOBS,), limits=LIMITS, approved=True),
                             ([[[3, 0], [2], [4]]], 'native', {}))

    def test_correct_counts_require_possible_counters(self):
        from gpu_bridge.compute.search_session import run
        batches = (((b'a' * 16385, (b'x',)),), ((b'b', (b'b',)),))
        rows = [[[0]], [[1]]]
        for uploads, launches, status in ((4, 3, 'retry'), (2, 2, 'retry'),
                                          (3, 4, 'retry'), (3, 3, 'verified')):
            stats = {'uploads': uploads, 'launches': launches}
            with self.subTest(stats=stats), patch('gpu_bridge.compute.candidate.isolated', return_value=(rows, stats)):
                result = run(batches, factory=cpu, limits=LIMITS, approved=True,
                             sample=lambda: Sample(LIMITS.device, monotonic(), 30, 4 << 30))
                self.assertEqual(result, (rows, status, stats if status == 'verified' else {}))

    def test_verified_batches_own_counts_and_counters(self):
        from gpu_bridge.compute.search_session import run
        row = [[3, 0]]
        counters = {'uploads': 1, 'launches': 2}
        with patch('gpu_bridge.compute.candidate.isolated', return_value=([row, row], counters)):
            rows, status, stats = run((JOBS[:1], JOBS[:1]), factory=cpu, limits=LIMITS,
                                      approved=True, sample=lambda: Sample(
                                          LIMITS.device, monotonic(), 30, 4 << 30))
        self.assertEqual((status, stats), ('verified', counters))
        rows[0][0].clear()
        stats.clear()
        self.assertEqual(rows[1], [[3, 0]])
        self.assertEqual(row, [[3, 0]])
        self.assertEqual(counters, {'uploads': 1, 'launches': 2})

    def test_wrong_result_discards_whole_session(self):
        from gpu_bridge.compute.search_session import run
        bad = ([[[3, 0], [2]], [[5]]], {'uploads': 2, 'launches': 3})
        with patch('gpu_bridge.compute.candidate.isolated', return_value=bad):
            result = run((JOBS[:2], JOBS[2:]), factory=cpu, limits=LIMITS,
                         approved=True, sample=lambda: Sample(
                             LIMITS.device, monotonic(), 30, 4 << 30))
        self.assertEqual(result, ([[[3, 0], [2]], [[4]]], 'retry', {}))
        with patch('gpu_bridge.compute.candidate.isolated', return_value=([[[True]]], bad[1])):
            result = run((((b'a', (b'a',)),),), factory=cpu, limits=LIMITS,
                         approved=True, sample=lambda: Sample(
                             LIMITS.device, monotonic(), 30, 4 << 30))
        self.assertEqual(result, ([[[1]]], 'retry', {}))
