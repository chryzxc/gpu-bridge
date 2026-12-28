"""Explicit PCI selection. No imports of vendor libraries until a reading is requested."""
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import re
from time import monotonic
from typing import Callable, Optional

from gpu_bridge.devices.lab_guard import Sample

PCI = Path('/sys/bus/pci/devices')


def _slot(value):
    if type(value) is not str or not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]', value):
        raise ValueError('expected a canonical PCI address')
    return value


def _counter(path):
    text = path.read_text(encoding='ascii').strip()
    if not text.isdecimal():
        raise ValueError('invalid sensor reading')
    return int(text)


@dataclass(frozen=True)
class Reading:
    slot: str
    total: int  # bytes
    free: int
    milli_c: Optional[int]


@dataclass(frozen=True)
class Provider:
    vendor: int
    read: Callable[[Path], Reading]
    memory: Optional[Callable[[Path], Reading]] = None


def _sysfs(path, *, memory_only=False):
    total = _counter(path / 'mem_info_vram_total')
    used = _counter(path / 'mem_info_vram_used')
    return Reading(path.name, total, total - used, None if memory_only else _temperature(path))


def _temperature(path):
    try:
        folders = list((path / 'hwmon').iterdir())
    except FileNotFoundError:
        return None
    values = [_counter(p) for folder in folders for p in folder.iterdir()
              if re.fullmatch(r'temp[0-9]+_input', p.name)]
    if values and min(values) <= 0:
        raise ValueError('invalid sensor reading')
    return max(values, default=None)


def _nvml(path, *, memory_only=False):
    import pynvml as nv
    try:
        return _query_nvml(path, nv, memory_only=memory_only)
    except nv.NVMLError as exc:
        raise OSError('NVML measurement failed') from exc


def _query_nvml(path, nv, *, memory_only=False):
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByPciBusId(path.name)
        bus = nv.nvmlDeviceGetPciInfo(handle).busId
        if isinstance(bus, bytes):
            bus = bus.decode('ascii')
        if len(bus) == 16 and bus.startswith('0000'):
            bus = bus[4:]
        if _slot(bus.lower()) != path.name:
            raise ValueError('wrong NVML device')
        memory = nv.nvmlDeviceGetMemoryInfo(handle)
        if memory_only:
            return Reading(path.name, memory.total, memory.free, None)
        temp = nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU)
        if type(temp) is not int:
            raise ValueError('invalid GPU temperature')
        return Reading(path.name, memory.total, memory.free, temp * 1000)
    finally:
        nv.nvmlShutdown()


def _intel(path, *, memory_only=False):
    from gpu_bridge.devices.intel_monitor import read
    return read(path, memory_only=memory_only)


DEFAULTS = (
    Provider(0x1002, _sysfs, memory=partial(_sysfs, memory_only=True)),
    Provider(0x10de, _nvml, memory=partial(_nvml, memory_only=True)),
    Provider(0x8086, _intel, memory=partial(_intel, memory_only=True)),
)


def _vendor(path):
    value = (path / 'vendor').read_text(encoding='ascii').strip()
    if not re.fullmatch(r'0x[0-9A-Fa-f]{4}', value):
        raise ValueError('invalid vendor identifier')
    return int(value, 16)


@dataclass(frozen=True)
class Binding:
    path: Path
    provider: Provider

    def snapshot(self):
        memory = self.provider.memory
        return self._checked_read(memory if memory is not None else self.provider.read)

    def _checked_read(self, read):
        if _vendor(self.path) != self.provider.vendor:
            raise PermissionError('device changed')
        r = read(self.path)
        if not (type(r) is Reading and _slot(r.slot) == self.path.name
                and type(r.total) is int and type(r.free) is int
                and 0 < r.total < 1 << 63 and 0 <= r.free <= r.total):
            raise ValueError('invalid device or memory reading')
        return r

    def sample(self):
        at = monotonic()
        r = self._checked_read(self.provider.read)
        if r.milli_c is None:
            raise FileNotFoundError('temperature required for trial')
        if type(r.milli_c) is not int or not 0 < r.milli_c < 1000000:
            raise ValueError('invalid temperature')
        return Sample(r.slot, at, r.milli_c / 1000, r.free)


def resolve(slot, root=PCI, providers=DEFAULTS):
    path = root / _slot(slot)
    vendor = _vendor(path)
    matches = [p for p in providers if p.vendor == vendor]
    if len(matches) != 1:
        raise PermissionError('expected one telemetry provider')
    return Binding(path, matches[0])


def discover(root=PCI, providers=DEFAULTS):
    """Filter out audio, bridges and other functions before opening a provider."""
    slots = []
    for path in root.iterdir():
        kind = (path / 'class').read_text(encoding='ascii').strip()
        if not re.fullmatch(r'0x[0-9a-fA-F]{6}', kind):
            raise ValueError('invalid PCI class')
        if kind[2:4] in ('03', '12') and _vendor(path) in {p.vendor for p in providers}:
            slots.append(path.name)
    if len(slots) != 1:
        raise RuntimeError('expected one monitored graphics device')
    return resolve(slots[0], root, providers)
