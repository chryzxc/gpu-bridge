import unittest
from gpu_bridge.devices.lab_guard import Limits, Sample
from unittest.mock import Mock, patch

from gpu_bridge.memory.memory_pool import Pool, SCRATCH, lab_pool
from gpu_bridge.memory.object_cache import PoCL


class MemoryPoolTests(unittest.TestCase):
    def setUp(self):
        self.device = Mock()
        self.device.upload.side_effect = lambda data: Mock(payload=data)
        self.device.download.side_effect = lambda buf, size: buf.payload
        self.free = Mock(return_value=65536)
        self.pool = Pool(self.device, SCRATCH + 6, reserve=64, available=self.free)
        self.addCleanup(self.pool.close)

    def test_lru_pressure_and_restore(self):
        a = self.pool.store(b'aaa')
        b = self.pool.store(b'bbb')
        self.assertEqual(self.pool.read(a, self.fail), b'aaa')
        c = self.pool.store(b'ccc')
        self.assertEqual(self.pool.stats()['allocated_bytes'], 6)
        self.assertIsNone(self.pool.stats()['dedicated_bytes'])
        self.assertEqual(self.pool.read(b, lambda: b'bbb'), b'bbb')
        with self.assertRaises(ValueError):
            self.pool.read(b, lambda: b'bad')
        self.free.return_value = 63
        self.assertEqual(self.pool.read(c, lambda: b'ccc'), b'ccc')
        self.assertEqual(self.pool.stats()['allocated_bytes'], 0)
        self.assertTrue(self.pool.stats()['disabled'])

    def test_observations_expire_and_migration_evicts(self):
        with patch('gpu_bridge.memory.memory_pool.monotonic', return_value=10):
            pool = Pool(self.device, SCRATCH + 6, reserve=64, available=self.free,
                        dedicated=lambda buf: buf.payload != b'abc')
            self.addCleanup(pool.close)
            t = pool.store(b'xyz')
            self.assertEqual(pool.stats()['dedicated_bytes'], 3)
            self.assertIsNone(pool.store(b'abc'))
            self.assertEqual(pool.stats()['allocated_bytes'], 3)
        with patch('gpu_bridge.memory.memory_pool.monotonic', return_value=11):
            self.assertIsNone(pool.stats()['dedicated_bytes'])
            pool.refresh()
            self.assertEqual(pool.stats()['dedicated_bytes'], 3)
            self.assertEqual(pool.read(t, self.fail), b'xyz')

    def test_loss_and_unavailable_telemetry(self):
        t = self.pool.store(b'aaa')
        self.device.scan.side_effect = RuntimeError('loss')
        self.assertEqual(self.pool.count(t, b'aa', lambda: b'aaa'), ('cpu', 2))
        self.assertTrue(self.pool.stats()['disabled'])
        self.assertEqual(self.pool.stats()['allocated_bytes'], 0)
        self.assertIsNone(self.pool.store(b'a'))

    def test_expiry_and_invalid_probe(self):
        with patch('gpu_bridge.memory.object_cache.monotonic', return_value=10), patch('gpu_bridge.memory.memory_pool.monotonic', return_value=10):
            t = self.pool.store(b'abc', ttl=1)
            self.assertIsNotNone(t)
        with patch('gpu_bridge.memory.object_cache.monotonic', return_value=11), patch('gpu_bridge.memory.memory_pool.monotonic', return_value=11):
            self.pool.refresh()
            self.assertEqual(self.pool.stats()['allocated_bytes'], 0)
            self.assertEqual(self.pool.read(t, lambda: b'abc'), b'abc')
        self.free.side_effect = OSError('missing')
        self.assertIsNone(self.pool.store(b'abc'))
        self.assertTrue(self.pool.stats()['disabled'])

    @patch('gpu_bridge.memory.memory_pool.monotonic', return_value=10)
    def test_lab_gate_and_pressure(self, clock):
        limits = Limits('fixture', 60, .5, 65536, 2 << 30, 4)
        binding = Mock(identity='fixture')
        sample = Mock(return_value=Sample('fixture', 10, 30, 3 << 30))
        with self.assertRaises(PermissionError):
            lab_pool(binding, limits, sample)
        sample.assert_not_called()
        pool = lab_pool(binding, limits, sample, approved=True)
        self.addCleanup(pool.close)
        self.assertIsNotNone(pool.store(b'abc'))
        sample.return_value = Sample('fixture', 10, 60, 3 << 30)
        pool.refresh()
        self.assertTrue(pool.stats()['disabled'])
        binding.upload.return_value.release.assert_called_once_with()

    @patch('gpu_bridge.memory.object_cache.monotonic', return_value=10)
    @patch('gpu_bridge.memory.memory_pool.monotonic', return_value=10)
    def test_release_crosses_deadline(self, clock, cache_clock):
        limits = Limits('fixture', 60, .5, 32768, 2 << 30, .1)
        binding = Mock(identity='fixture')
        sample = Mock(return_value=Sample('fixture', 10, 30, 3 << 30))
        pool = lab_pool(binding, limits, sample, approved=True)
        self.addCleanup(pool.close)
        self.assertIsNotNone(pool.store(bytes(20000)))
        binding.upload.return_value.release.side_effect = lambda: setattr(clock, 'return_value', 10.2)
        self.assertIsNone(pool.store(bytes(20000)))
        binding.upload.assert_called_once()
        self.assertTrue(pool.stats()['disabled'])

    @patch('gpu_bridge.memory.object_cache.monotonic', return_value=10)
    @patch('gpu_bridge.memory.memory_pool.monotonic', return_value=10)
    def test_probe_crosses_freshness_limit(self, clock, cache_clock):
        limits = Limits('fixture', 60, .1, 32768, 2 << 30, 4)
        binding = Mock(identity='fixture')
        sample = Mock(return_value=Sample('fixture', 10, 30, 3 << 30))
        probe = Mock(return_value=True)
        pool = lab_pool(binding, limits, sample, approved=True, dedicated=probe)
        self.addCleanup(pool.close)
        ticket = pool.store(b'aaa')
        self.assertIsNotNone(ticket)

        def slow(buf):
            clock.return_value = 10.2
            return True

        probe.side_effect = slow
        self.assertEqual(pool.count(ticket, b'aa', lambda: b'aaa'), ('cpu', 2))
        binding.upload.assert_called_once()
        binding.cl.Program.return_value.build.return_value.matches.assert_not_called()
        self.assertTrue(pool.stats()['disabled'])

    def test_pocl_compute_without_payload_readback(self):
        device = PoCL()
        pool = Pool(device, 65536, reserve=64, available=lambda: 1 << 20)
        self.addCleanup(pool.close)
        t = pool.store(b'ababa')
        self.assertIsNotNone(t)
        with patch.object(device, 'download', side_effect=AssertionError):
            self.assertEqual(pool.count(t, b'aba', self.fail), ('device', 2))
            self.assertEqual(pool.count(t, b'b', self.fail), ('device', 2))
        self.assertEqual(pool.read(t, self.fail), b'ababa')
        pool.close()
        self.assertEqual(pool.read(t, lambda: b'ababa'), b'ababa')
