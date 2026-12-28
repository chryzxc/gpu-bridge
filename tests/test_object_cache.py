import unittest
from unittest.mock import Mock, patch

from gpu_bridge.memory.object_cache import ObjectCache, PoCL


class Device:
    def __init__(self):
        self.buffers = []

    def upload(self, data):
        buf = Mock(data=data)
        self.buffers.append(buf)
        return buf

    def download(self, buf, size):
        return buf.data


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.device = Device()
        self.cache = ObjectCache(self.device, 6, reserve=2)
        self.addCleanup(self.cache.clear)

    def test_pocl_roundtrip(self):
        cache = ObjectCache(PoCL(), 4096)
        self.addCleanup(cache.clear)
        data = bytes(range(256)) * 7 + b'\x00'
        self.assertTrue(cache.put('sample', data, free=4096))
        result = cache.get('sample')
        self.assertIs(type(result), bytes)
        self.assertEqual(result, data)
        cache.clear()
        self.assertFalse(cache.disabled)
        self.assertEqual(cache.used, 0)

    def test_lru_and_release_once(self):
        for key in 'ab':
            self.assertTrue(self.cache.put(key, b'abc', free=8))
        self.assertEqual(self.cache.get('a'), b'abc')
        self.assertTrue(self.cache.put('c', b'xyz', free=5))
        self.assertIsNone(self.cache.get('b'))
        self.assertEqual(self.cache.used, 6)
        self.assertTrue(self.cache.evict('a'))
        self.assertFalse(self.cache.evict('a'))
        self.assertEqual(self.cache.used, 3)
        self.cache.clear()
        self.cache.clear()
        for buf in self.device.buffers:
            buf.release.assert_called_once_with()

    def test_replacement_invalidates_old_generation_even_on_refusal(self):
        old = self.cache.put('a', b'abc', free=5)
        new = self.cache.put('a', b'def', free=5)
        self.assertGreater(new, old)
        self.assertIsNone(self.cache.get('a', generation=old))
        self.assertEqual(self.cache.get('a', generation=new), b'def')
        self.assertFalse(self.cache.put('a', b'1234567', free=100))
        self.assertIsNone(self.cache.get('a'))
        self.assertEqual(self.cache.used, 0)

    def test_pressure_requires_fresh_headroom(self):
        for free in (None, True, -1, 4, float('nan')):
            self.assertTrue(self.cache.put('a', b'abc', free=5))
            self.assertFalse(self.cache.put('b', b'abc', free=free))
            self.assertEqual(self.cache.used, 0)
            self.assertFalse(self.cache.disabled)

    def test_invalid_inputs(self):
        for budget, reserve in ((0, 0), (True, 0), (2, -1), (2, False)):
            with self.assertRaises(ValueError):
                ObjectCache(self.device, budget, reserve)
        with self.assertRaises(ValueError):
            self.cache.put('a', bytearray(b'a'), free=5)
        for ttl in (0, -1, float('nan'), float('inf'), True):
            self.assertFalse(self.cache.put('a', b'a', free=5, ttl=ttl))
        self.assertFalse(self.cache.put('a', b'', free=5))
        self.assertFalse(self.device.buffers)

    @patch('gpu_bridge.memory.object_cache.monotonic')
    def test_expiry_before_and_during_copy(self, clock):
        clock.return_value = 1
        self.cache.put('a', b'abc', free=5, ttl=1)
        self.cache.put('b', b'def', free=5, ttl=2)
        clock.return_value = 2
        self.assertIsNone(self.cache.get('a'))
        self.assertEqual(self.cache.used, 3)

        def delayed(buf, size):
            clock.return_value = 3
            return buf.data

        self.device.download = delayed
        self.assertIsNone(self.cache.get('b'))
        self.assertEqual(self.cache.used, 0)
        self.assertFalse(self.cache.disabled)

    def test_upload_reservation_and_loss(self):
        self.cache.put('a', b'abc', free=5)
        seen = []

        def fail(data):
            seen.append(self.cache.used)
            raise MemoryError

        self.device.upload = fail
        self.assertFalse(self.cache.put('b', b'def', free=5))
        self.assertFalse(self.cache.put('b', b'def', free=5))
        self.assertEqual(seen, [6])
        self.assertTrue(self.cache.disabled)
        self.assertEqual(self.cache.used, 0)
        self.device.buffers[0].release.assert_called_once_with()

    def test_cancelled_upload_releases_reservation(self):
        self.cache.put('a', b'abc', free=5)
        self.device.upload = Mock(side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            self.cache.put('b', b'def', free=5)
        self.assertEqual(self.cache.used, 0)
        self.assertTrue(self.cache.disabled)
        self.device.buffers[0].release.assert_called_once_with()

    def test_release_failure_blocks_reallocation(self):
        self.cache.put('a', b'abc', free=5)
        self.device.buffers[0].release.side_effect = RuntimeError('lost')
        self.assertFalse(self.cache.put('b', b'1234', free=6))
        self.assertTrue(self.cache.disabled)
        self.assertEqual(self.cache.used, 0)
        self.assertEqual(len(self.device.buffers), 1)

    def test_corruption_and_short_read(self):
        for bad in (b'xyz', b'ab', bytearray(b'abc')):
            cache = ObjectCache(self.device, 6)
            cache.put('a', b'abc', free=6)
            self.device.buffers[-1].data = bad
            self.assertIsNone(cache.get('a'))
            self.assertTrue(cache.disabled)
            self.assertEqual(cache.used, 0)

    def test_lost_device_during_download_and_cleanup(self):
        for key in 'ab':
            self.cache.put(key, b'abc', free=5)
        self.device.download = Mock(side_effect=RuntimeError('lost'))
        self.device.buffers[0].release.side_effect = RuntimeError('lost')
        self.assertIsNone(self.cache.get('a'))
        self.assertIsNone(self.cache.get('b'))
        self.assertTrue(self.cache.disabled)
        self.assertEqual(self.cache.used, 0)
        self.device.download.assert_called_once()
        for buf in self.device.buffers:
            buf.release.assert_called_once_with()
