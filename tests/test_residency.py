import unittest
from unittest.mock import Mock, mock_open, patch

from gpu_bridge.devices.lab_guard import Limits, Sample
from gpu_bridge.memory.memory_pool import lab_pool
from gpu_bridge.memory.residency import ClientMemory, _read

SLOT = '0000:01:00.0'
REPORT = b'''drm-driver: amdgpu
drm-pdev: 0000:01:00.0
drm-client-id: 12
drm-total-vram: 32 MiB
drm-resident-vram: 2 MiB
drm-memory-vram: 2048 KiB
drm-resident-gtt: 4 KiB
drm-resident-cpu: 0
'''


class ResidencyTests(unittest.TestCase):
    def test_client_scope(self):
        with patch('gpu_bridge.memory.residency.open', mock_open(read_data=REPORT)) as reader:
            self.assertEqual(_read(7, SLOT, 12), ClientMemory(2 << 20, 4096, 0))
            reader.assert_called_once_with('/proc/self/fdinfo/7', 'rb')
            reader().read.assert_called_once_with(65537)
            self.assertIsNone(_read(7, SLOT, 13))
            self.assertIsNone(_read(7, '0000:02:00.0', 12))

    def test_unavailable_is_not_zero(self):
        for raw in (REPORT[:-1], REPORT + REPORT, REPORT + b'x' * 65536 + b'\n',
                    REPORT.replace(b'amdgpu', b'other'), REPORT.replace(b'2048', b'1'),
                    REPORT.replace(b'4 KiB', b'-4 KiB'), REPORT.replace(b'4 KiB', b'4 KB'),
                    REPORT.replace(b'4 KiB', b'18446744073709551615 MiB'),
                    REPORT.replace(b'resident-gtt', b'total-gtt')):
            with patch('gpu_bridge.memory.residency.open', mock_open(read_data=raw)):
                self.assertIsNone(_read(7, SLOT, 12))
        with patch('gpu_bridge.memory.residency.open', side_effect=OSError):
            self.assertIsNone(_read(7, SLOT, 12))

    @patch('gpu_bridge.memory.memory_pool.monotonic', return_value=10)
    def test_lab_only_and_deadline(self, clock):
        limits = Limits(SLOT, 60, .1, 32768, 2 << 30, 4)
        binding = Mock(identity=SLOT)
        sample = Mock(return_value=Sample(SLOT, 10, 30, 3 << 30))
        with patch('gpu_bridge.memory.residency.open') as reader:
            stream = reader.return_value.__enter__.return_value
            stream.read.return_value = REPORT
            pool = lab_pool(binding, limits, sample, approved=True)
            self.addCleanup(pool.close)
            self.assertIsNone(pool.client_residency())
            for bad in ((True, 12), (-1, 12), (7, None), ('../7', 12)):
                with self.assertRaises(ValueError):
                    lab_pool(binding, limits, sample, approved=True, client=bad)
            reader.assert_not_called()
            pool = lab_pool(binding, limits, sample, approved=True, client=(7, 12))
            self.addCleanup(pool.close)
            self.assertEqual(pool.client_residency().vram_bytes, 2 << 20)
            self.assertIsNone(pool.stats()['dedicated_bytes'])

            def delayed(size):
                clock.return_value = 10.2
                return REPORT

            stream.read.side_effect = delayed
            self.assertIsNone(pool.client_residency())
            self.assertTrue(pool.stats()['disabled'])
            self.assertIsNone(pool.client_residency())
            self.assertEqual(reader.call_count, 2)
