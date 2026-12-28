import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gpu_bridge.devices import lab_linux as lab
from gpu_bridge.devices import probe
from gpu_bridge.devices.lab_guard import Limits
from gpu_bridge.devices import telemetry as tm

SLOT = '0000:12:01.0'
OTHER = '0000:12:02.0'
LIMITS = Limits(SLOT, 65, .5, 32768, 2 << 30, 4)


class Adapters(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.device = self.root / SLOT
        self.device.mkdir()
        (self.device / 'class').write_text('0x030000')
        self.vendor = self.device / 'vendor'
        self.vendor.write_text('0xfffe')
        self.read = Mock(return_value=tm.Reading(SLOT, 4 << 20, 2 << 20, 42000))
        self.source = tm.Provider(0xfffe, self.read)

    def test_extension_and_normalization(self):
        bound = tm.resolve(SLOT, self.root, (self.source,))
        sample = bound.sample()
        self.assertEqual((sample.device, sample.free, sample.temp), (SLOT, 2 << 20, 42))
        self.read.assert_called_once_with(self.device)
        self.vendor.write_text('0x1002')
        with self.assertRaises(PermissionError):
            bound.sample()

    def test_ambiguous_missing_and_malformed(self):
        for providers in ((), (self.source, self.source), tm.DEFAULTS):
            with self.assertRaises(PermissionError):
                tm.resolve(SLOT, self.root, providers)
        for slot in ('../bad', '', SLOT.upper().replace('12', 'FF') + ' '):
            with self.assertRaises(ValueError):
                tm.resolve(slot, self.root)
        self.read.assert_not_called()

    def test_reject_untrusted_measurements(self):
        bound = tm.resolve(SLOT, self.root, (self.source,))
        for fields in [(OTHER, 2, 1, 1), (SLOT, 0, 0, 1), (SLOT, 1, 2, 1),
                       (SLOT, 2, -1, 1), (SLOT, 2, True, 1), (SLOT, 2, 1, 0),
                       (SLOT, 2, 1, float('nan'))]:
            self.read.return_value = tm.Reading(*fields)
            with self.assertRaises(ValueError):
                bound.sample()

    def test_nvml_lifecycle_and_identity(self):
        self.vendor.write_text('0x10de')
        api = Mock()
        api.NVMLError = RuntimeError
        pci = SimpleNamespace(busId=b'00000000:12:01.0')
        api.nvmlDeviceGetPciInfo.return_value = pci
        api.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(total=4096, free=1024)
        api.nvmlDeviceGetTemperature.return_value = 53
        with patch.dict('sys.modules', pynvml=api):
            bound = tm.resolve(SLOT, self.root)
            sample = bound.sample()
            self.assertEqual((sample.free, sample.temp), (1024, 53))
            api.nvmlDeviceGetHandleByPciBusId.assert_called_once_with(SLOT)
            pci.busId = '0000:12:02.0'
            with self.assertRaises(ValueError):
                bound.sample()
            self.assertEqual(api.nvmlShutdown.call_count, 2)

    def test_probe_preserves_memory_only_contract(self):
        self.vendor.write_text('0x1002')
        (self.device / 'mem_info_vram_total').write_text('4194304')
        (self.device / 'mem_info_vram_used').write_text('1048576')
        self.assertEqual(probe.snapshot(self.root), {'free_mib': 3, 'total_mib': 4})
        with self.assertRaises(OSError):
            tm.resolve(SLOT, self.root).sample()
        other = self.root / OTHER
        other.mkdir()
        (other / 'class').write_text('0x030200')
        (other / 'vendor').write_text('0x10de')
        with self.assertRaises(RuntimeError):
            probe.snapshot(self.root)

    def test_probe_skips_malformed_sysfs_temperature(self):
        self.vendor.write_text('0x1002')
        (self.device / 'mem_info_vram_total').write_text('4194304')
        (self.device / 'mem_info_vram_used').write_text('1048576')
        hwmon = self.device / 'hwmon' / 'hwmon0'
        hwmon.mkdir(parents=True)
        (hwmon / 'temp1_input').write_text('invalid')
        with patch.object(tm, '_temperature', wraps=tm._temperature) as temperature:
            self.assertEqual(probe.snapshot(self.root), {'free_mib': 3, 'total_mib': 4})
            temperature.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'invalid sensor reading'):
                tm.resolve(SLOT, self.root).sample()
            temperature.assert_called_once_with(self.device)

    def test_probe_skips_malformed_nvml_temperature(self):
        self.vendor.write_text('0x10de')
        api = Mock()
        api.NVMLError = RuntimeError
        api.nvmlDeviceGetPciInfo.return_value = SimpleNamespace(busId=SLOT)
        api.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(total=4 << 20, free=3 << 20)
        api.nvmlDeviceGetTemperature.return_value = 'invalid'
        with patch.dict('sys.modules', pynvml=api):
            self.assertEqual(probe.snapshot(self.root), {'free_mib': 3, 'total_mib': 4})
            api.nvmlDeviceGetTemperature.assert_not_called()
            api.nvmlShutdown.assert_called_once_with()
            with self.assertRaisesRegex(ValueError, 'invalid GPU temperature'):
                tm.resolve(SLOT, self.root).sample()
            api.nvmlDeviceGetTemperature.assert_called_once()
            self.assertEqual(api.nvmlShutdown.call_count, 2)

    def test_lab_routing_and_refusal(self):
        bound = tm.resolve(SLOT, self.root, (self.source,))
        with patch.object(lab, 'resolve', return_value=bound) as pick, patch.object(lab, 'lab_trial') as trial:
            with self.assertRaises(PermissionError):
                lab.run(b'aa', (b'a',), limits=LIMITS)
            pick.assert_not_called()
            lab.run(b'aa', (b'a',), approved=True, limits=LIMITS)
            self.assertEqual(trial.call_args.kwargs['read_sample']().temp, 42)
            trial.reset_mock()
            pick.side_effect = PermissionError('unsupported')
            self.assertEqual(lab.run(b'aa', (b'a',), approved=True, limits=LIMITS), ([2], 'native'))
            trial.assert_not_called()

    def test_prelaunch_loss_stops_instead_of_rebinding(self):
        bound = tm.resolve(SLOT, self.root, (self.source,))
        self.read.side_effect = [tm.Reading(SLOT, 4 << 30, 3 << 30, 42000), OSError('lost')]
        with patch.object(lab, 'resolve', return_value=bound) as resolve, patch('gpu_bridge.compute.candidate.mp.get_context') as context:
            ctx = context.return_value
            ctx.Pipe.return_value = (Mock(), Mock())
            ctx.Process.return_value.pid = None
            with self.assertRaisesRegex(OSError, 'lost'):
                lab.run(b'aa', (b'a',), approved=True, limits=LIMITS)
            resolve.assert_called_once()
            ctx.Process.return_value.start.assert_not_called()

    def test_missing_optional_library_does_not_start_worker(self):
        self.vendor.write_text('0x10de')
        bound = tm.resolve(SLOT, self.root)
        with patch.dict('sys.modules', pynvml=None), patch.object(lab, 'resolve', return_value=bound), \
                patch.object(lab, 'lab_trial') as trial:
            self.assertEqual(lab.run(b'aa', (b'a',), approved=True, limits=LIMITS), ([2], 'native'))
            trial.assert_not_called()

    def test_no_legacy_compute_bypass(self):
        with self.assertRaises(RuntimeError):
            probe.exercise()
