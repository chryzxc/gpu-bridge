import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

from gpu_bridge.devices.inventory import enumerate_gpus, recommend


def gpu(slot, shared=0, size=1000000):
    return Obj(slot=slot, type=4, available=True, extensions='cl_khr_pci_bus_info',
               vendor_id=0x1002, host_unified_memory=shared, global_mem_size=size,
               max_mem_alloc_size=size // 2, driver_version='fixture')


A, B = '0000:01:00.0', '0000:02:00.0'


class Inventory(unittest.TestCase):
    def inventory(self, *devices, approved=True):
        platform = Obj(get_devices=lambda: devices)
        cl = Obj(device_type=Obj(GPU=4), get_platforms=lambda: [platform])
        with patch('gpu_bridge.devices.inventory._pci', side_effect=lambda d: d.slot), patch.dict('sys.modules', pyopencl=cl):
            return enumerate_gpus(approved=approved)

    def test_no_implicit_discovery(self):
        with self.assertRaises(PermissionError):
            self.inventory(gpu(A), approved=1)

    def test_filter_and_rank_only_approved_slots(self):
        rows = self.inventory(gpu(A), gpu(B, size=2000000), Obj(type=2))
        self.assertEqual(recommend(rows, {A, B}, 65536).slot, B)
        self.assertEqual(recommend(rows, {A}, 65536).slot, A)
        self.assertIsNone(recommend(rows, set(), 65536))
        self.assertIsNone(recommend(rows, {A}, 600000))

    def test_unsupported_ambiguous_and_shared(self):
        unsupported = gpu(B)
        unsupported.vendor_id = 0xffff
        for devices in [(gpu(A), gpu(A)), (gpu(A, 1), unsupported), (gpu(A, None),)]:
            self.assertIsNone(recommend(self.inventory(*devices), {A, B}, 32768))
        self.assertTrue(self.inventory(gpu(A, 1))[0].shared)
