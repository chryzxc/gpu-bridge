import io
import json
import tempfile
import unittest
from time import monotonic
from unittest.mock import patch

from gpu_bridge.routing.adaptive import Adaptive
from gpu_bridge.routing.warm import Job
from gpu_bridge.memory.memory_pool import Pool
from gpu_bridge.memory.object_cache import PoCL
from tests.test_qualification import sessions


def sample(**updates):
    state = dict(at=monotonic(), cpu=80, ram=40, gpu=5, free=3 << 30,
                 opportunities=[dict(classification='user-cpu', confidence='high', prior_runs=3)])
    state.update(updates)
    return state


class Scheduled(unittest.TestCase):
    def test_pressure_and_learning(self):
        out = io.StringIO()
        state = sample()
        with Adaptive(backend='pocl', approved=True, events=out, observe=lambda: state) as run, \
                patch.object(run.worker, 'start') as start, patch.object(run.worker, 'check'), \
                patch.object(run.worker, 'run', return_value=[65536]):
            for updates in [dict(at=-1), dict(ram=5), dict(gpu=95), dict(free=2 << 30),
                            dict(cpu=10, opportunities=[]), dict(cpu=10)]:
                state = sample(**updates)
                self.assertEqual(run.apply(Job('sum', b'\x01' * 65536)), 65536)
            start.assert_called_once()
        rows = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual([x['reason'] for x in rows],
                         ['unobserved', 'pressure', 'pressure', 'pressure', 'idle', 'calibration'])
        self.assertIn('paired_delta_ns', rows[-1])
        from gpu_bridge.api.live import report
        out.seek(0)
        self.assertEqual(report(out)['invalid'], 0)

    def test_file_recovery(self):
        from gpu_bridge.memory.pages import Pages
        pool = Pool(PoCL(), 65536, reserve=64, available=lambda: 1 << 20)
        self.addCleanup(pool.close)
        with tempfile.TemporaryFile() as f:
            f.write(b'a' * 8192 + b'b')
            f.flush()
            with Pages(pool, f, page_size=4096) as pages:
                self.assertEqual(pages.read(8190, 3), b'aab')
                self.assertGreater(pool.stats()['allocated_bytes'], 0)
                pool.close()
                self.assertEqual(pages.read(4094, 4), b'aaaa')
                f.seek(0)
                f.write(b'x')
                f.flush()
                with self.assertRaises(ValueError):
                    pages.read(0, 1)
            self.assertFalse(f.closed)

    def test_memory_gate(self):
        from gpu_bridge.routing.warm_report import review_memory
        data = sessions()
        for s in data:
            for row in s['cold'] + s['warm']:
                row.update(native_rss=500, routed_rss=300, dedicated=250, recovered=True)
        self.assertTrue(review_memory(data)['eligible'])
        row = data[1]['warm'][0]
        for field, value in [('dedicated', 0), ('recovered', False), ('routed_rss', 500), ('physical', False)]:
            with patch.dict(row, {field: value}):
                self.assertFalse(review_memory(data)['eligible'])
