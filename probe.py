"""Read video memory counters or request a gated OpenCL experiment. No user files or persistent GPU resources."""
import argparse
import json
import statistics
import time
from pathlib import Path

MIB = 1 << 20


APPROVED_DEVICES = frozenset()


def allowed(name, free_mib):
    return name in APPROVED_DEVICES and free_mib is not None and free_mib >= 512


def verify(expected, actual):
    if expected != actual:
        raise ValueError('result mismatch; discard GPU data')


def snapshot():
    devices = list(Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_vram_total'))
    if len(devices) != 1:
        raise RuntimeError('expected one VRAM device')
    total = int(devices[0].read_text())
    used = int(devices[0].with_name('mem_info_vram_used').read_text())
    if not 0 <= used <= total:
        raise RuntimeError('invalid VRAM counters')
    return {'total_mib': total / MIB, 'free_mib': (total - used) / MIB}


def exercise():
    if not APPROVED_DEVICES:
        raise RuntimeError('GPU execution disabled: no qualified device profiles')
    import numpy as np
    import pyopencl as cl

    devices = [d for p in cl.get_platforms() if p.name.lower() == 'rusticl'
               for d in p.get_devices() if d.type & cl.device_type.GPU]
    before = snapshot()
    if len(devices) != 1 or not allowed(devices[0].name, before['free_mib']):
        raise RuntimeError('no eligible single device or insufficient headroom')
    ctx = cl.Context(devices)
    queue = cl.CommandQueue(ctx)
    kernel = cl.Program(ctx, '''
        kernel void invert(global uchar *data) {
            size_t i = get_global_id(0);
            data[i] = 255 - data[i];
        }
    ''').build().invert
    data = np.random.default_rng(42).integers(0, 256, 16 * MIB, dtype=np.uint8)
    buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, data.nbytes)
    result = np.empty_like(data)
    expected = np.empty_like(data)
    times = {'cpu': [], 'gpu_with_transfers': []}
    for i in range(12):
        data[0] = i
        for route in (list(times) if i % 2 else list(reversed(times))):
            start = time.perf_counter_ns()
            if route == 'cpu':
                np.subtract(255, data, out=expected)
            else:
                cl.enqueue_copy(queue, buf, data, is_blocking=False)
                kernel(queue, data.shape, None, buf)
                cl.enqueue_copy(queue, result, buf, is_blocking=True)
            if i:
                times[route].append((time.perf_counter_ns() - start) / 1e6)
        verify(expected.tobytes(), result.tobytes())
    return {'device': devices[0].name, 'driver': devices[0].driver_version,
            'buffer_mib': data.nbytes / MIB, 'verified': 12,
            'median_ms': {k: statistics.median(v) for k, v in times.items()},
            'samples_ms': times, 'before': before, 'during': snapshot()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exercise', action='store_true', help='opt in to synthetic GPU work')
    print(json.dumps(exercise() if parser.parse_args().exercise else snapshot(), indent=2))
