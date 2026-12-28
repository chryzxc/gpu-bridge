"""Read-only Linux Level Zero Sysman adapter. See docs/intel.md for ABI sources."""
import ctypes as c
from math import ceil

from gpu_bridge.devices.telemetry import Reading, _slot


U32, U64, Handle = c.c_uint32, c.c_uint64, c.c_void_p
HEADER = [('stype', U32), ('pNext', c.c_void_p)]


class PCI(c.Structure):
    _fields_ = HEADER + [('address', U32 * 4), ('gen', c.c_int32), ('width', c.c_int32),
                         ('maxBandwidth', c.c_int64), ('counterFlags', c.c_uint8 * 3)]


class Core(c.Structure):
    # Embedded ze_device_properties_t, retained for ABI layout only.
    _fields_ = HEADER + [('typeThroughClock', U32 * 6), ('maxMemAllocSize', U64),
                         ('contextsThroughSlices', U32 * 7), ('timerResolution', U64),
                         ('timestampBits', U32 * 2), ('uuid', c.c_uint8 * 16),
                         ('name', c.c_char * 256)]


class Device(c.Structure):
    _fields_ = HEADER + [('core', Core), ('numSubdevices', U32), ('strings', c.c_char * 384)]


class DeviceExt(c.Structure):
    _fields_ = HEADER + [('uuid', c.c_uint8 * 16), ('type', U32), ('flags', U32)]


DOMAIN = HEADER + [('type', U32), ('onSubdevice', c.c_uint8), ('subdeviceId', U32)]


class Memory(c.Structure):
    _fields_ = DOMAIN + [('location', U32), ('physicalSize', U64),
                         ('busWidth', c.c_int32), ('numChannels', c.c_int32)]


class State(c.Structure):
    _fields_ = HEADER + [('health', U32), ('free', U64), ('size', U64)]


class Sensor(c.Structure):
    _fields_ = DOMAIN + [('maxTemperature', c.c_double), ('thresholdFlags', c.c_uint8 * 3)]


def _call(api, name, *args):
    try:
        fn = getattr(api, name)
    except AttributeError as exc:
        raise OSError('missing Sysman entry point') from exc
    # Arguments are native ctypes values, including pointer-width handles.
    fn.restype = U32
    if fn(*args) != 0:
        raise OSError(f'{name} failed')


def _handles(api, name, *parents):
    count = U32()
    _call(api, name, *parents, c.pointer(count), None)
    if not 0 < count.value <= 4096:
        raise OSError('missing or invalid Sysman enumeration')
    items = (Handle * count.value)()
    _call(api, name, *parents, c.pointer(count), items)
    if count.value != len(items) or not all(items) or len(set(items)) != len(items):
        raise OSError('inconsistent Sysman enumeration')
    return [Handle(item) for item in items]


def _device(api, slot):
    matches = []
    for driver in _handles(api, 'zesDriverGet'):
        for device in _handles(api, 'zesDeviceGet', driver):
            pci = PCI(stype=2)
            pci.address[:] = (0xffffffff,) * 4
            _call(api, 'zesDevicePciGetProperties', device, c.pointer(pci))
            if _slot('%04x:%02x:%02x.%x' % tuple(pci.address)) == slot:
                matches.append(device)
    if len(matches) != 1:
        raise PermissionError('expected one matching Sysman device')
    ext = DeviceExt(stype=0x2d)  # Driver ORs flags into zeroed storage.
    props = Device(stype=1, pNext=c.addressof(ext))
    _call(api, 'zesDeviceGetProperties', matches[0], c.pointer(props))
    if ext.type != 1 or ext.flags & 3:  # GPU, neither integrated nor a subdevice
        raise PermissionError('expected a discrete root GPU')
    return matches[0]


def _memory(api, device):
    local = []
    for module in _handles(api, 'zesDeviceEnumMemoryModules', device):
        props = Memory(stype=0xb, location=0xffffffff)
        _call(api, 'zesMemoryGetProperties', module, c.pointer(props))
        if props.location == 0:  # ZES_MEM_LOC_SYSTEM
            continue
        if props.location != 1 or props.onSubdevice:
            raise PermissionError('unrecognized or partial memory domain')
        local.append((module, props.physicalSize))
    if len(local) != 1:
        raise PermissionError('expected one device-local memory domain')
    module, total = local[0]
    state = State(stype=0x1e, free=0xffffffffffffffff)
    _call(api, 'zesMemoryGetState', module, c.pointer(state))
    return total, state.free  # Binding validates both byte counts.


def _temperature(api, device):
    values = []
    for sensor in _handles(api, 'zesDeviceEnumTemperatureSensors', device):
        props = Sensor(stype=0x14, type=0xffffffff)
        _call(api, 'zesTemperatureGetProperties', sensor, c.pointer(props))
        if props.type not in (0, 1) or props.onSubdevice:  # GLOBAL or GPU
            continue
        temp = c.c_double()
        _call(api, 'zesTemperatureGetState', sensor, c.pointer(temp))
        if not 0 < temp.value < 1000:
            raise ValueError('invalid Sysman temperature')
        values.append(ceil(temp.value * 1000))
    if not values:
        raise OSError('missing device temperature')
    return max(values)


def read(path, *, memory_only=False):
    api = c.CDLL('libze_loader.so.1')
    _call(api, 'zesInit', U32(1))  # ZES_INIT_FLAG_GPU_ONLY
    device = _device(api, path.name)
    total, free = _memory(api, device)
    return Reading(path.name, total, free, None if memory_only else _temperature(api, device))