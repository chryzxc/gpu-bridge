import random
import unittest
from unittest.mock import patch

from resident import Search, PoCL, pressure


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = PoCL()

    def setUp(self):
        self.s = Search(self.device, budget=8192, block=128)
        self.addCleanup(self.s.clear)

    def test_real_kernel(self):
        rng = random.Random(42)
        for n in (0, 1, 127, 128, 129, 257, 2049):
            data = bytes(rng.randrange(3) for _ in range(n))
            for needle in (b'\x00', b'\x01\x02', data[120:139] or b'x', b'x'*140):
                want = sum(data.startswith(needle, i) for i in range(n))
                self.assertEqual(self.s.count(data, needle), want)
        self.assertGreater(self.s.launches, 0)
        self.assertFalse(self.s.disabled)

    def test_overlap_and_version(self):
        self.assertEqual(self.s.count(b'a'*259, b'aaa'), 257)
        cold = self.s.uploads
        self.assertGreater(cold, 0)
        self.assertEqual(self.s.count(b'a'*259, b'aa'), 258)
        self.assertEqual(self.s.uploads, cold)
        self.assertEqual(self.s.count(b'b'*259, b'aa'), 0)
        self.assertGreater(self.s.uploads, cold)
        with self.assertRaises(ValueError):
            self.s.count(b'abc', b'')

    def test_pressure_and_eviction(self):
        self.assertEqual(pressure('some avg10=11.00 avg60=2.1 total=1'), 11)
        for psi in (None, float('nan'), 12):
            self.assertEqual(self.s.count(b'aaa', b'aa', psi=psi), 2)
        self.assertEqual(self.s.uploads, 0)
        for i in range(90):
            self.assertEqual(self.s.count(bytes([i])*128, bytes([i])), 128)
            self.assertLessEqual(self.s.used, 8192)
        self.assertGreater(self.s.evictions, 0)
        self.assertFalse(self.s.disabled)

    def test_lost_device(self):
        self.s.count(b'abc', b'a')
        with patch.object(self.device, 'scan', side_effect=RuntimeError('lost')) as fail:
            self.assertEqual(self.s.count(b'aaaa', b'aa'), 3)
            self.assertEqual(self.s.count(b'ab', b'a'), 1)
            fail.assert_called_once()
        self.assertTrue(self.s.disabled)
        self.assertEqual(self.s.used, 0)

    def test_expired(self):
        with self.assertRaises(TimeoutError):
            self.s.count(b'abc', b'a', deadline=0)
        self.assertEqual(self.s.uploads, 0)
