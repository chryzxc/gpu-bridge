"""Single-owner, synchronous search engine. CPU OpenCL only."""
from collections import OrderedDict
from hashlib import sha256
from time import monotonic


def pressure(text):
    """Parse a supplied Linux PSI sample. Never poll the host implicitly."""
    for row in text.splitlines():
        if row.startswith('some '):
            try:
                value = float(dict(x.split('=') for x in row.split()[1:])['avg10'])
                return value if 0 <= value <= 100 else None
            except (KeyError, ValueError):
                return None
    return None


KERNEL = r"""
__kernel void matches(__global const uchar *data, __global const uchar *pattern,
                      uint size, uint starts, __global uint *counts) {
    uint id = get_global_id(0), hits = 0;
    for (uint i = id; i < starts; i += get_global_size(0)) {
        uint j = 0;
        while (j < size && data[i+j] == pattern[j]) ++j;
        hits += j == size;
    }
    counts[id] = hits;
}
"""


class PoCL:
    def __init__(self):
        import pyopencl as cl
        devices = [d for p in cl.get_platforms() if p.name == 'Portable Computing Language'
                   for d in p.get_devices(device_type=cl.device_type.CPU)
                   if d.type == cl.device_type.CPU]
        if len(devices) != 1:
            raise RuntimeError('expected one PoCL CPU device')
        self.cl = cl
        self.ctx = cl.Context(devices)
        self.queue = cl.CommandQueue(self.ctx)
        self.kernel = cl.Program(self.ctx, KERNEL).build().matches
        self.errors = (cl.Error, RuntimeError, MemoryError)

    def upload(self, data):
        flags = self.cl.mem_flags
        return self.cl.Buffer(self.ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=data)

    def scan(self, buf, needle, starts, lanes):
        import numpy as np
        result = np.empty(lanes, dtype=np.uint32)
        pattern = self.upload(needle)
        try:
            out = self.cl.Buffer(self.ctx, self.cl.mem_flags.WRITE_ONLY, result.nbytes)
            try:
                self.kernel(self.queue, (lanes,), None, buf, pattern, np.uint32(len(needle)),
                            np.uint32(starts), out)
                self.cl.enqueue_copy(self.queue, result, out, is_blocking=True)
                return int(result.sum())
            finally:
                out.release()
        finally:
            pattern.release()


def _check(deadline):
    if deadline is not None and not monotonic() < deadline:
        raise TimeoutError('deadline reached')


def _cpu(data, needle, deadline):
    hits = start = 0
    while True:
        _check(deadline)
        i = data.find(needle, start)
        if i < 0:
            _check(deadline)
            return hits
        hits += 1
        start = i + 1


class Search:
    def __init__(self, device, budget=16 << 20, block=1 << 18):
        if type(block) is not int or type(budget) is not int or not 1 <= block <= budget <= 16 << 20:
            raise ValueError('invalid buffer limits')
        self.device, self.budget, self.block = device, budget, block
        self.cache = OrderedDict()
        self.used = self.uploads = self.evictions = self.launches = 0
        self.disabled = False

    def _drop(self):
        _, (buf, size) = self.cache.popitem(last=False)
        self.used -= size
        buf.release()

    def clear(self, *, strict=False):
        failure = None
        while self.cache:
            try:
                self._drop()
            except self.device.errors as exc:
                self.disabled = True
                failure = exc
        # Drain all entries before invalidating an otherwise successful trial.
        if strict and failure is not None:
            raise RuntimeError('buffer release failed') from failure

    def _resident(self, view, scratch):
        key = sha256(view).digest()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key][0]
        while self.used + len(view) + scratch > self.budget or len(self.cache) >= 1024:
            self._drop()
            self.evictions += 1
        buf = self.device.upload(view)
        self.cache[key] = buf, len(view)
        self.used += len(view)
        self.uploads += 1
        return buf

    def count(self, data, needle, *, psi=None, deadline=None):
        """Use native search unless given a valid low-pressure sample."""
        if type(data) is not bytes or type(needle) is not bytes or not needle:
            raise ValueError('expected immutable bytes and a nonempty pattern')
        _check(deadline)
        if len(needle) > len(data):
            return 0
        lanes = min(256, self.block)
        scratch = 32 + 4 * lanes
        if (self.disabled or type(psi) not in (float, int) or not 0 <= psi < 10
                or len(needle) > 32 or self.block + 31 + scratch > self.budget):
            if type(psi) not in (float, int) or not 0 <= psi < 10:
                self.clear()
            return _cpu(data, needle, deadline)
        total = 0
        starts = len(data) - len(needle) + 1
        try:
            for i in range(0, starts, self.block):
                _check(deadline)
                # Fixed lookahead permits reuse across pattern lengths.
                chunk = memoryview(data)[i:i + self.block + 31]
                buf = self._resident(chunk, scratch)
                _check(deadline)
                n = min(self.block, starts - i)
                hits = self.device.scan(buf, needle, n, lanes)
                self.launches += 1
                _check(deadline)
                if not 0 <= hits <= n:
                    raise RuntimeError('invalid device count')
                total += hits
            return total
        except self.device.errors:
            self.disabled = True
            self.clear()
            return _cpu(data, needle, deadline)

    def files(self, paths, needle, *, psi=None, deadline=None):
        """Count each immutable regular file separately, with bounded input reads."""
        import os
        from stat import S_ISREG

        if type(needle) is not bytes or not 1 <= len(needle) <= 32:
            raise ValueError('expected 1 to 32 pattern bytes')

        def version(st):
            return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

        results = []
        overlap = len(needle) - 1
        for path in paths:
            _check(deadline)
            if not S_ISREG(os.stat(path).st_mode):
                raise ValueError('regular files only')
            total = 0
            tail = b''
            with open(path, 'rb') as stream:
                before = version(os.fstat(stream.fileno()))
                while True:
                    _check(deadline)
                    chunk = stream.read(self.block)
                    if not chunk:
                        break
                    window = tail + chunk
                    total += self.count(window, needle, psi=psi, deadline=deadline)
                    tail = window[-overlap:] if overlap else b''
                if before != version(os.fstat(stream.fileno())) or before != version(os.stat(path)):
                    raise RuntimeError('source changed during scan')
            _check(deadline)
            results.append(total)
        return results
