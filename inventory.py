"""Read-only, opt-in OpenCL inventory. Recommendations are never permissions."""
from collections import Counter
from dataclasses import dataclass

from lab_linux import _pci
from telemetry import DEFAULTS


@dataclass(frozen=True)
class Capability:
    slot: str
    vendor: int
    driver: str
    shared: bool
    total: int
    allocation: int
    monitored: bool


def enumerate_gpus(*, approved=False, providers=DEFAULTS):
    if approved is not True:
        raise PermissionError('isolated inventory approval required')
    import pyopencl as cl
    vendors = Counter(p.vendor for p in providers)
    rows = []
    for platform in cl.get_platforms():
        for d in platform.get_devices():
            if (d.type != cl.device_type.GPU or not d.available
                    or 'cl_khr_pci_bus_info' not in d.extensions.split()):
                continue
            rows.append(Capability(_pci(d), d.vendor_id, d.driver_version,
                                   d.host_unified_memory != 0, d.global_mem_size,
                                   d.max_mem_alloc_size, vendors[d.vendor_id] == 1))
    return tuple(sorted(rows, key=lambda r: r.slot))


def recommend(rows, allowed_slots, budget):
    """Rank static capacity only. Live admission stays with the lab guard."""
    if type(budget) is not int or not 32768 <= budget <= 16 << 20:
        raise ValueError('invalid application budget')
    if type(allowed_slots) not in (set, frozenset):
        raise ValueError('expected an explicit slot set')
    rows = tuple(rows)
    counts = Counter(r.slot for r in rows)
    eligible = (r for r in rows if counts[r.slot] == 1 and r.slot in allowed_slots
                and r.monitored and not r.shared and r.driver
                and budget <= r.allocation <= r.total)
    return min(eligible, key=lambda r: (-r.total, r.slot), default=None)
