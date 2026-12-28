"""Optional worker-local Linux DRM accounting, never individual buffer evidence."""
from dataclasses import dataclass
from functools import partial
import re

from gpu_bridge.devices.telemetry import _slot


@dataclass(frozen=True)
class ClientMemory:
    vram_bytes: int
    gtt_bytes: int
    cpu_bytes: int


def _size(text):
    match = re.fullmatch(r'([0-9]{1,20})(?:[ \t]+(KiB|MiB))?', text)
    if not match:
        raise ValueError('invalid memory counter')
    value = int(match[1]) << {None: 0, 'KiB': 10, 'MiB': 20}[match[2]]
    if value >= 1 << 64:
        raise ValueError('memory counter overflow')
    return value


def _region(fields, region):
    # Older amdgpu reports the same statistic under drm-memory-.
    values = {_size(fields[key]) for key in ('drm-resident-' + region, 'drm-memory-' + region)
              if key in fields}
    if len(values) != 1:
        raise ValueError('missing or inconsistent resident memory')
    return values.pop()


def _read(fd, slot, expected):
    try:
        with open(f'/proc/self/fdinfo/{fd}', 'rb') as stream:
            raw = stream.read(65537)
        if len(raw) > 65536 or not raw.endswith(b'\n') or b'\0' in raw:
            return None
        fields = {}
        for line in raw[:-1].decode('ascii').split('\n'):
            key, sep, value = line.partition(':')
            if not sep or not key or key in fields or any(c.isspace() for c in key):
                return None
            fields[key] = value.strip(' \t')
        if (fields.get('drm-driver') != 'amdgpu' or fields.get('drm-pdev') != slot
                or fields.get('drm-client-id') != str(expected)):
            return None
        return ClientMemory(*(_region(fields, name) for name in ('vram', 'gtt', 'cpu')))
    except (OSError, ValueError):
        return None


def client_reader(slot, client):
    """Borrow one existing descriptor; the supervisor supplies its known identity."""
    if (type(client) is not tuple or len(client) != 2
            or type(client[0]) is not int or not 0 <= client[0] < 1 << 31
            or type(client[1]) is not int or not 0 <= client[1] < 1 << 64):
        raise ValueError('expected a descriptor and DRM client ID')
    return partial(_read, client[0], _slot(slot), client[1])
