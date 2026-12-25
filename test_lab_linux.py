import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import lab_linux as lab


SLOT = '0000:12:01.0'


class LinuxFixtures(unittest.TestCase):
    def test_no_implicit_access(self):
        with patch.object(lab, '_sample') as read:
            for approval in (False, 1, 'yes'):
                with self.assertRaises(PermissionError):
                    lab.run(b'a', (b'a',), limits=None, approved=approval)
            read.assert_not_called()

    def test_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            device = root / SLOT
            sensors = device / 'hwmon/hwmon0'
            sensors.mkdir(parents=True)
            (device / 'mem_info_vram_total').write_text('2048')
            used = device / 'mem_info_vram_used'
            used.write_text('128')
            (sensors / 'temp1_input').write_text('38000')
            hot = sensors / 'temp2_input'
            hot.write_text('67500')
            sample = lab._sample(SLOT, root)
            self.assertEqual((sample.device, sample.temp, sample.free), (SLOT, 67.5, 1920))
            for value in ('-1', '4096', 'NaN'):
                used.write_text(value)
                with self.assertRaises(ValueError):
                    lab._sample(SLOT, root)
            used.write_text('0')
            hot.write_text('invalid')
            with self.assertRaises(ValueError):
                lab._sample(SLOT, root)
            for bad in ('../other', '0000:12:20.0', SLOT+'\n'):
                with self.assertRaises(ValueError):
                    lab._sample(bad, root)

    def test_selection(self):
        cl = Mock()
        cl.device_type.GPU = 4
        gpu = SimpleNamespace(type=4, extensions='cl_khr_pci_bus_info', available=True)
        platform = Mock()
        cl.get_platforms.return_value = [platform]
        with patch.object(lab, '_pci', return_value=SLOT) as pci:
            for devices in ([], [gpu, gpu], [SimpleNamespace(type=2)],
                            [SimpleNamespace(type=4, extensions='', available=True)]):
                platform.get_devices.return_value = devices
                with self.assertRaises(PermissionError):
                    lab._select(cl, SLOT)
            platform.get_devices.return_value = [gpu]
            self.assertIs(lab._select(cl, SLOT), gpu)
            pci.return_value = '0000:12:02.0'
            with self.assertRaises(PermissionError):
                lab._select(cl, SLOT)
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
