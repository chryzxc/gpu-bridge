import ctypes as c
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from gpu_bridge.devices import intel_monitor as intel
from gpu_bridge.devices import telemetry as tm


def enumerate_handles(*handles):
    def fill(*args):
        count, out = args[-2:]
        if out is not None:
            out[:] = handles
        count.contents.value = len(handles)
        return 0
    return fill


class IntelMonitor(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        slot = '0001:ab:1f.3'
        (root / slot).mkdir()
        (root / slot / 'vendor').write_text('0x8086')
        self.api = api = Mock()
        loader = patch('ctypes.CDLL', return_value=api)
        self.addCleanup(loader.stop)
        self.load = loader.start()
        self.bound = tm.resolve(slot, root)
        self.load.assert_not_called()
        api.zesInit.return_value = 0
        api.zesDriverGet.side_effect = enumerate_handles(1)
        api.zesDeviceGet.side_effect = enumerate_handles(2, 3)
        api.zesDeviceEnumMemoryModules.side_effect = enumerate_handles(4, 5)
        api.zesDeviceEnumTemperatureSensors.side_effect = enumerate_handles(6, 7)
        self.domains = {2: 0, 3: 1}
        self.flags = 0
        self.locations = {4: 0, 5: 1}
        self.capacity, self.free = 4096, 1024
        self.temps = {6: 48.25, 7: 47.5}

        def pci(handle, out):
            out.contents.address[:] = self.domains[handle.value], 0xab, 31, 3
            return 0

        def device(handle, out):
            self.assertEqual(handle.value, 3)
            ext = c.cast(out.contents.pNext, c.POINTER(intel.DeviceExt)).contents
            self.assertEqual(ext.stype, 0x2d)
            ext.type = 1
            ext.flags |= self.flags
            return 0

        def memory(handle, out):
            out.contents.location = self.locations[handle.value]
            out.contents.physicalSize = self.capacity
            return 0

        def state(handle, out):
            self.assertEqual(handle.value, 5)
            out.contents.free = self.free
            return 0

        def sensor(handle, out):
            out.contents.type = handle.value - 6
            return 0

        def temperature(handle, out):
            out.contents.value = self.temps[handle.value]
            return 0

        api.zesDevicePciGetProperties.side_effect = pci
        api.zesDeviceGetProperties.side_effect = device
        api.zesMemoryGetProperties.side_effect = memory
        api.zesMemoryGetState.side_effect = state
        api.zesTemperatureGetProperties.side_effect = sensor
        api.zesTemperatureGetState.side_effect = temperature

    def test_snapshot_skips_system_memory_and_temperature(self):
        self.free = 0
        self.assertEqual(self.bound.snapshot(), tm.Reading('0001:ab:1f.3', 4096, 0, None))
        self.api.zesDeviceEnumTemperatureSensors.assert_not_called()
        self.api.zesTemperatureGetState.assert_not_called()

    def test_lab_requires_valid_temperature(self):
        sample = self.bound.sample()
        self.assertEqual((sample.free, sample.temp), (1024, 48.25))
        for invalid in (0, -1, float('nan'), float('inf')):
            self.temps[7] = invalid
            with self.assertRaises(ValueError):
                self.bound.sample()
        self.api.zesDeviceEnumTemperatureSensors.side_effect = enumerate_handles()
        with self.assertRaises(OSError):
            self.bound.sample()

    def test_no_match_or_duplicate(self):
        for domain in (0, 1):
            self.domains = {2: domain, 3: domain}
            with self.assertRaises(PermissionError):
                self.bound.snapshot()
        self.api.zesMemoryGetState.assert_not_called()

    def test_integrated_or_subdevice(self):
        for self.flags in (1, 2):
            with self.assertRaises(PermissionError):
                self.bound.snapshot()

    def test_missing_or_ambiguous_local_memory(self):
        for location in (0, 1):
            self.locations = {4: location, 5: location}
            with self.assertRaises(PermissionError):
                self.bound.snapshot()

    def test_unknown_capacity_or_inconsistent_free(self):
        for self.capacity, self.free in ((0, 0), (4096, 4097)):
            with self.assertRaises(ValueError):
                self.bound.snapshot()

    def test_sysman_errors(self):
        self.api.zesMemoryGetState.side_effect = None
        self.api.zesMemoryGetState.return_value = 1
        with self.assertRaises(OSError):
            self.bound.snapshot()
        del self.api.zesInit
        with self.assertRaises(OSError):
            self.bound.snapshot()
        self.load.side_effect = OSError('missing loader')
        with self.assertRaises(OSError):
            self.bound.snapshot()