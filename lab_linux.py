"""Opt-in Linux lab only. Importing this module does not touch a device."""
from contextlib import contextmanager
from functools import partial
from time import monotonic
from types import SimpleNamespace

from candidate import lab_trial, native, number, validate
from lab_guard import Limits
from telemetry import DEFAULTS, _slot, resolve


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


def _select(cl, slot, vendor):
    _slot(slot)
    matches = [d for platform in cl.get_platforms() for d in platform.get_devices()
               if d.type == cl.device_type.GPU and d.available
               and 'cl_khr_pci_bus_info' in d.extensions.split() and _pci(d) == slot]
    if len(matches) != 1:
        raise PermissionError('expected one matching GPU')
    device = matches[0]
    if device.vendor_id != vendor or device.host_unified_memory != 0:
        raise PermissionError('wrong vendor or shared memory')
    return device


@contextmanager
def _bind(slot, *, vendor):
    import pyopencl as cl
    device = _select(cl, slot, vendor)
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


def run(data, keys, *, limits, approved=False, cancel=None, providers=DEFAULTS):
    if approved is not True or type(limits) is not Limits:
        raise PermissionError('approved isolated lab required')
    validate(data, keys)
    if not 0 < len(data) <= 1 << 20 or type(limits.budget) is not int or limits.budget < 32768:
        raise ValueError('invalid trial size')
    if cancel is not None and cancel.is_set():
        raise InterruptedError('cancelled')
    _slot(limits.device)
    if not number(limits.duration) or limits.duration <= 0:
        raise ValueError('invalid duration')
    end = monotonic() + limits.duration
    try:
        binding = resolve(limits.device, providers=providers)
        initial = binding.sample()
    except (OSError, ImportError, ValueError):
        # No trustworthy monitor: never start a worker. Later failures must
        # propagate through the supervisor rather than switching providers.
        return native(data, keys, end, cancel), 'native'

    first = iter((initial,))

    def read_sample():
        sample = next(first, None)
        return binding.sample() if sample is None else sample

    factory = partial(_bind, vendor=binding.provider.vendor)
    return lab_trial(data, keys, factory=factory, limits=limits, approved=True,
                     read_sample=read_sample, cancel=cancel)


def run_batches(batches, *, limits, approved=False, cancel=None, providers=DEFAULTS):
    """Disposable lab only; not part of the single-call local smoke check."""
    from search_session import oracle, prepare, run as session
    end = prepare(batches, limits, approved, cancel)
    _slot(limits.device)
    try:
        binding = resolve(limits.device, providers=providers)
        initial = binding.sample()
    except (OSError, ImportError, ValueError):
        return oracle(batches, end, cancel), 'native', {}
    first = [initial]

    def sample():
        return first.pop() if first else binding.sample()

    return session(batches, factory=partial(_bind, vendor=binding.provider.vendor),
                   limits=limits, sample=sample, approved=approved, cancel=cancel, deadline=end)
