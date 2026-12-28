import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gpu_bridge.devices import lab_linux as lab
from gpu_bridge.devices.lab_guard import Limits, Sample


SLOT = '0000:12:01.0'
POLICY = Limits(SLOT, 65, .5, 32768, 2 << 30, 4)


class LinuxFixtures(unittest.TestCase):
    def test_no_implicit_access(self):
        with patch.object(lab, 'resolve') as read:
            for approval in (False, 1, 'yes'):
                with self.assertRaises(PermissionError):
                    lab.run(b'a', (b'a',), limits=None, approved=approval)
            read.assert_not_called()

    def test_unsafe_limits_never_open_a_provider(self):
        with patch.object(lab, 'resolve') as resolve, patch.object(lab, 'lab_trial') as trial:
            for change in (dict(ceiling=66), dict(max_age=.51), dict(duration=5),
                           dict(budget=32767), dict(budget=(16 << 20) + 1),
                           dict(reserve=(2 << 30) - 1), dict(duration=True),
                           dict(ceiling=float('nan')), dict(max_age=float('inf')),
                           dict(budget=32768.0), dict(reserve=2.0 ** 31)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    lab.run(b'a', (b'a',), limits=replace(POLICY, **change), approved=True)
            resolve.assert_not_called()
            trial.assert_not_called()

    def test_setup_and_verification_share_the_original_deadline(self):
        now = 10

        def resolve(*args, **kwargs):
            nonlocal now
            now = 13
            binding = Mock()
            binding.sample.side_effect = lambda: Sample(SLOT, now, 40, 3 << 30)
            return binding

        def finish(*args, **kwargs):
            nonlocal now
            self.assertEqual(kwargs['end'], 14)
            now = 14
            return [1]

        with (patch.object(lab, 'resolve', side_effect=resolve),
              patch('gpu_bridge.compute.candidate.monotonic', side_effect=lambda: now),
              patch('gpu_bridge.compute.candidate.isolated', side_effect=finish) as worker):
            with self.assertRaises(TimeoutError):
                lab.run(b'a', (b'a',), limits=POLICY, approved=True)
            worker.assert_called_once()

    def test_outer_deadline_cuts_off_provider_lookup_before_sampling(self):
        binding = Mock()
        now = 10

        def resolve(*args, **kwargs):
            nonlocal now
            now = 11
            return binding

        with (patch.object(lab, 'resolve', side_effect=resolve) as lookup,
              patch('gpu_bridge.compute.candidate.monotonic', side_effect=lambda: now),
              patch('gpu_bridge.compute.candidate.isolated') as worker):
            with self.assertRaises(TimeoutError):
                lab.run(b'a', (b'a',), limits=POLICY, approved=True, deadline=11)
            lookup.assert_called_once()
            binding.sample.assert_not_called()
            worker.assert_not_called()

    def test_prelaunch_changes_abort_and_close_unstarted_child(self):
        for change, error in (('memory', PermissionError), ('cancel', InterruptedError),
                              ('deadline', TimeoutError)):
            cancel = Event()
            now = 10
            free = POLICY.reserve + POLICY.budget
            child = Mock(pid=None)

            def setup(**kwargs):
                nonlocal free
                if change == 'memory':
                    free -= 1
                return child

            def sample():
                nonlocal now
                if context.return_value.Process.called:
                    if change == 'cancel':
                        cancel.set()
                    if change == 'deadline':
                        now = 14
                return Sample(SLOT, now, 40, free)

            with (self.subTest(change=change), patch.object(lab, 'resolve') as resolve,
                  patch('gpu_bridge.compute.candidate.monotonic', side_effect=lambda: now),
                  patch('gpu_bridge.compute.candidate.mp.get_context') as context):
                ctx = context.return_value
                ctx.Pipe.return_value = (Mock(), Mock())
                ctx.Process.side_effect = setup
                resolve.return_value.sample.side_effect = sample
                with self.assertRaises(error):
                    lab.run(b'a', (b'a',), limits=POLICY, approved=True, cancel=cancel)
                ctx.Process.assert_called_once()
                child.start.assert_not_called()
                child.close.assert_called_once()
                for pipe in ctx.Pipe.return_value:
                    pipe.close.assert_called_once()

    def test_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            device = root / SLOT
            device.mkdir()
            (device / 'vendor').write_text('0x1002')
            sensors = device / 'hwmon/hwmon0'
            sensors.mkdir(parents=True)
            (device / 'mem_info_vram_total').write_text('2048')
            used = device / 'mem_info_vram_used'
            used.write_text('128')
            (sensors / 'temp1_input').write_text('38000')
            hot = sensors / 'temp2_input'
            hot.write_text('67500')
            sample = lab.resolve(SLOT, root).sample()
            self.assertEqual((sample.device, sample.temp, sample.free), (SLOT, 67.5, 1920))
            for value in ('-1', '4096', 'NaN'):
                used.write_text(value)
                with self.assertRaises(ValueError):
                    lab.resolve(SLOT, root).sample()
            used.write_text('0')
            hot.write_text('invalid')
            with self.assertRaises(ValueError):
                lab.resolve(SLOT, root).sample()
            for bad in ('../other', '0000:12:20.0', SLOT+'\n'):
                with self.assertRaises(ValueError):
                    lab.resolve(bad, root).sample()

    def test_selection(self):
        cl = Mock()
        cl.device_type.GPU = 4
        gpu = SimpleNamespace(type=4, vendor_id=0x1002, host_unified_memory=0, extensions='cl_khr_pci_bus_info', available=True)
        platform = Mock()
        cl.get_platforms.return_value = [platform]
        with patch.object(lab, '_pci', return_value=SLOT) as pci:
            for devices in ([], [gpu, gpu], [SimpleNamespace(type=2)],
                            [SimpleNamespace(type=4, extensions='', available=True)]):
                platform.get_devices.return_value = devices
                with self.assertRaises(PermissionError):
                    lab._select(cl, SLOT, 0x1002)
            platform.get_devices.return_value = [gpu]
            self.assertIs(lab._select(cl, SLOT, 0x1002), gpu)
            with self.assertRaises(PermissionError):
                lab._select(cl, SLOT, 0x10de)
            gpu.host_unified_memory = 1
            with self.assertRaises(PermissionError):
                lab._select(cl, SLOT, 0x1002)
            gpu.host_unified_memory = 0
            pci.return_value = '0000:12:02.0'
            with self.assertRaises(PermissionError):
                lab._select(cl, SLOT, 0x1002)
            cl.Context.assert_not_called()

    def test_query_layout(self):
        import ctypes as c
        def query(ptr, key, size, out, returned):
            self.assertEqual((key, size), (0x410F, 16))
            out[:] = [0, 18, 1, 0]
            c.cast(returned, c.POINTER(c.c_size_t))[0] = size
            return 0
        with patch('ctypes.CDLL') as library:
            fn = library.return_value.clGetDeviceInfo
            fn.side_effect = query
            device = SimpleNamespace(int_ptr=1)
            self.assertEqual(lab._pci(device), SLOT)
            fn.side_effect = None
            for code in (-1, 0):
                fn.return_value = code
                with self.assertRaises(PermissionError):
                    lab._pci(device)
