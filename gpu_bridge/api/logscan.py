"""Aggregate literal matches in bounded, independent application logs."""
import json
import sys

from gpu_bridge.compute.candidate import native, validate


def scan(sources, keys, *, approved=False, limits=None, cancel=None):
    if type(sources) is not tuple or not 1 <= len(sources) <= 16:
        raise ValueError('expected 1-16 logs')
    size = 0
    for data in sources:
        validate(data, keys)
        size += len(data)
        if not data or size > 1 << 20:
            raise ValueError('expected nonempty logs totaling at most 1 MiB')
    if approved is True:
        from gpu_bridge.devices.lab_linux import run_batches
        batches = tuple(((data, keys),) for data in sources)
        rows, status, stats = run_batches(batches, limits=limits, approved=True, cancel=cancel)
        counts = [row[0] for row in rows]
    else:
        counts = [native(data, keys, cancel=cancel) for data in sources]
        status, stats = 'native', {}
    return dict(counts=list(map(sum, zip(*counts))), status=status, stats=stats)


if __name__ == '__main__':
    try:
        patterns = tuple(arg.encode('utf-8') for arg in sys.argv[1:])
        validate(b'', patterns)
        print(json.dumps(scan((sys.stdin.buffer.read((1 << 20) + 1),), patterns)))
    except ValueError:
        sys.exit('Expected 1-16 UTF-8 literals (1-32 bytes each) and 1 byte to 1 MiB on stdin')
