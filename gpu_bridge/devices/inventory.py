"""Read-only, opt-in OpenCL inventory. Recommendations are never permissions."""
from collections import Counter
from dataclasses import dataclass

from gpu_bridge.devices.lab_linux import _pci
from gpu_bridge.devices.telemetry import DEFAULTS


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


def _screen(row, counts, budget):
    if counts[row.slot] != 1:
        return 'ambiguous'
    if row.shared:
        return 'shared'
    if not row.driver:
        return 'missing_driver'
    if not row.monitored:
        return 'no_monitor'
    if not budget <= row.allocation <= row.total:
        return 'capacity'
    return 'candidate'


def assessment(rows):
    """Count static screening outcomes for a 16 MiB buffer, without slot IDs."""
    counts = Counter(row.slot for row in rows)
    return dict(Counter(_screen(row, counts, 16 << 20) for row in rows))


def recommend(rows, allowed_slots, budget):
    """Rank static capacity only. Live admission stays with the lab guard."""
    if type(budget) is not int or not 32768 <= budget <= 16 << 20:
        raise ValueError('invalid application budget')
    if type(allowed_slots) not in (set, frozenset):
        raise ValueError('expected an explicit slot set')
    rows = tuple(rows)
    counts = Counter(r.slot for r in rows)
    eligible = (r for r in rows if r.slot in allowed_slots
                and _screen(r, counts, budget) == 'candidate')
    return min(eligible, key=lambda r: (-r.total, r.slot), default=None)
