"""No system counters or physical devices are opened by these contracts."""
import io
import json
import unittest
from time import monotonic
from unittest.mock import patch, Mock

from gpu_bridge.routing.adaptive import Adaptive
from gpu_bridge.routing.warm import Job


class LiveAdmission(unittest.TestCase):
    slot = '0000:01:00.0'
    job = Job('sum', b'\x01' * 65536)

    def test_linux_counters(self):
        from gpu_bridge.routing.pressure import LinuxPressure
        binding = Mock()
        binding.sample.return_value = Mock(device=self.slot, temp=42, free=4 << 30)
        with patch('gpu_bridge.routing.pressure.resolve', return_value=binding), \
                patch('gpu_bridge.routing.pressure._counter', return_value=15), \
                patch('gpu_bridge.routing.pressure.ticks', side_effect=[(100, 50), (200, 121)]), \
                patch('gpu_bridge.routing.pressure.available', return_value=75):
            sample = LinuxPressure(self.slot)()
        self.assertEqual((sample['cpu'], sample['ram'], sample['gpu']), (71, 75, 15))

    def test_missing_counters_never_launch(self):
        out = io.StringIO()
        with patch('gpu_bridge.routing.pressure.ticks', side_effect=OSError), \
                Adaptive(backend='gpu', device=self.slot, approved=True, events=out) as run, \
                patch.object(run.worker, 'start') as start:
            self.assertEqual(run.apply(self.job), 65536)
            start.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())['reason'], 'unobserved')

    def test_pressure_change_during_startup(self):
        out = io.StringIO()
        state = dict(at=monotonic(), cpu=80, ram=40, gpu=0, free=3 << 30, opportunities=[])
        with Adaptive(backend='gpu', approved=True, device=self.slot, events=out,
                      observe=lambda: state) as run, \
                patch.object(run.worker, 'start', side_effect=lambda: state.update(gpu=98)), \
                patch.object(run.worker, 'run') as dispatch:
            self.assertEqual(run.apply(self.job), 65536)
            dispatch.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())['reason'], 'pressure')
