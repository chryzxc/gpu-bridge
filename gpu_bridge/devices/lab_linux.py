"""Opt-in Linux lab only. Importing this module does not touch a device."""
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

from gpu_bridge.compute.candidate import checkpoint, lab_trial, native, prepare_trial
from gpu_bridge.devices.telemetry import DEFAULTS, _slot, resolve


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


def _initial(limits, providers, end, cancel):
    _slot(limits.device)
    checkpoint(end, cancel)
    try:
        binding = resolve(limits.device, providers=providers)
    except (OSError, ImportError, ValueError):
        return None
    checkpoint(end, cancel)
    try:
        first = [binding.sample()]
    except (OSError, ImportError, ValueError):
        return None
    checkpoint(end, cancel)

    def sample():
        return first.pop() if first else binding.sample()

    return partial(_bind, vendor=binding.provider.vendor), sample


def run(data, keys, *, limits, approved=False, cancel=None, providers=DEFAULTS, deadline=None):
    end = prepare_trial(data, keys, limits, approved, deadline)
    initial = _initial(limits, providers, end, cancel)
    if initial is None:
        return native(data, keys, end, cancel), 'native'
    factory, sample = initial
    return lab_trial(data, keys, factory=factory, limits=limits, approved=approved,
                     read_sample=sample, cancel=cancel, deadline=end)


def run_batches(batches, *, limits, approved=False, cancel=None, providers=DEFAULTS):
    """Disposable lab only; not part of the single-call local smoke check."""
    from gpu_bridge.compute.search_session import oracle, prepare, run as session
    end = prepare(batches, limits, approved, cancel)
    initial = _initial(limits, providers, end, cancel)
    if initial is None:
        return oracle(batches, end, cancel), 'native', {}
    factory, sample = initial
    return session(batches, factory=factory, limits=limits, sample=sample,
                   approved=approved, cancel=cancel, deadline=end)
