"""Opt-in Linux lab only. Importing this module does not touch a device."""
from contextlib import contextmanager
from pathlib import Path
import re
from time import monotonic
from types import SimpleNamespace

from candidate import lab_trial, validate
from lab_guard import Limits, Sample


def _slot(value):
    if type(value) is not str or not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]', value):
        raise ValueError('expected a canonical PCI address')
    return value


def _counter(path):
    text = path.read_text(encoding='ascii').strip()
    if not text.isdecimal():
        raise ValueError('invalid sensor reading')
    return int(text)


def _sample(slot, root=Path('/sys/bus/pci/devices')):
    at = monotonic()
    path = root / _slot(slot)
    total = _counter(path / 'mem_info_vram_total')
    used = _counter(path / 'mem_info_vram_used')
    if not total or used > total:
        raise ValueError('inconsistent counters')
    # iterdir propagates I/O errors instead of silently omitting a sensor.
    temperatures = [_counter(p) for folder in (path / 'hwmon').iterdir()
                    for p in folder.iterdir() if re.fullmatch(r'temp[0-9]+_input', p.name)]
    if not temperatures or min(temperatures) <= 0:
        raise ValueError('missing temperature')
    return Sample(slot, at, max(temperatures) / 1000, total - used)


def _pci(device):
    import ctypes as c
    query = c.CDLL('libOpenCL.so.1').clGetDeviceInfo
    query.argtypes = [c.c_void_p, c.c_uint32, c.c_size_t, c.c_void_p, c.POINTER(c.c_size_t)]
    query.restype = c.c_int32
    fields = (c.c_uint32 * 4)()
    returned = c.c_size_t()
    size = c.sizeof(fields)
    # CL_DEVICE_PCI_BUS_INFO_KHR, Khronos OpenCL-Headers CL/cl_ext.h
    if query(device.int_ptr, 0x410F, size, fields, c.byref(returned)) or returned.value != size:
        raise PermissionError('cannot confirm device identity')
    return _slot('%04x:%02x:%02x.%x' % tuple(fields))


def _select(cl, slot):
    _slot(slot)
    matches = [d for platform in cl.get_platforms() for d in platform.get_devices()
               if d.type == cl.device_type.GPU and d.available
               and 'cl_khr_pci_bus_info' in d.extensions.split() and _pci(d) == slot]
    if len(matches) != 1:
        raise PermissionError('expected one matching GPU')
    return matches[0]


@contextmanager
def _bind(slot):
    import pyopencl as cl
    device = _select(cl, slot)
    ctx = cl.Context([device])
    queue = cl.CommandQueue(ctx, device)
    try:
        def upload(data):
            flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
            return cl.Buffer(ctx, flags, hostbuf=data)
        yield SimpleNamespace(identity=_pci(queue.device), cl=cl, ctx=ctx, queue=queue,
                              upload=upload, errors=(cl.Error, RuntimeError, MemoryError))
    finally:
        queue.finish()


def run(data, keys, *, limits, approved=False, cancel=None):
    if approved is not True or type(limits) is not Limits:
        raise PermissionError('approved isolated lab required')
    validate(data, keys)
    if not 0 < len(data) <= 1 << 20 or type(limits.budget) is not int or limits.budget < 32768:
        raise ValueError('invalid trial size')
    if cancel is not None and cancel.is_set():
        raise InterruptedError('cancelled')
    return lab_trial(data, keys, factory=_bind, limits=limits, approved=True,
                     read_sample=lambda: _sample(limits.device), cancel=cancel)
