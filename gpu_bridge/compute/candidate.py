"""Opt-in CPU OpenCL trial. No physical device discovery."""
import multiprocessing as mp
import random
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from math import isfinite
from statistics import median
from time import monotonic

from gpu_bridge.compute.resident import PoCL, Search


PROGRAM = r"""
__kernel void batch(__global const uchar *src, __global const uchar *keys,
                    uint length, uint starts, uint row, __global uint *out) {
    uint lane = get_global_id(0), k = get_global_id(1);
    uint offset = k * 33, width = keys[offset], hits = 0;
    for (uint i = lane; i < starts && i + width <= length; i += get_global_size(0)) {
        uint j = 0;
        while (j < width && src[i+j] == keys[offset+1+j]) ++j;
        hits += j == width;
    }
    out[(row * get_global_size(1) + k) * get_global_size(0) + lane] = hits;
}
"""


def validate(data, keys):
    if (type(data) is not bytes or type(keys) is not tuple or not 1 <= len(keys) <= 16
            or any(type(k) is not bytes or not 1 <= len(k) <= 32 for k in keys)):
        raise ValueError('expected bytes and a tuple of 1-16 patterns of 1-32 bytes')


class Batch(Search):
    def __init__(self, device, **kwargs):
        super().__init__(device, **kwargs)
        self.kernel = device.cl.Program(device.ctx, PROGRAM).build().batch
        self.peak = self.transfers = self.moved = 0

    def many(self, data, keys):
        import numpy as np
        validate(data, keys)
        if self.disabled:
            raise RuntimeError('quarantined')
        d = self.device
        lanes = 128
        packed = b''.join(bytes([len(k)]) + k.ljust(32, b'\0') for k in keys)
        # Preserve the single-block admission limit. Use spare capacity for
        # distinct output rows, never a larger source block or launch.
        row_bytes = len(keys) * lanes * np.dtype(np.uint32).itemsize
        capacity = (self.budget - self.block - 31 - len(packed)) // row_bytes
        if capacity < 1:
            raise ValueError('insufficient application buffer budget')
        totals = [0] * len(keys)
        if not data:
            return totals
        blocks = (len(data) + self.block - 1) // self.block
        rows = min(4, blocks, capacity)
        # Don't trade a reusable input set for a larger readback group.
        # Reserve even the boundary overlap; repeated blocks may use less.
        if blocks <= 1024:
            working_set = sum(min(self.block + 31, len(data) - i)
                              for i in range(0, len(data), self.block))
            reusable = (self.budget - working_set - len(packed)) // row_bytes
            if reusable >= 1:
                rows = min(rows, reusable)
        result = np.empty((rows, len(keys), lanes), dtype=np.uint32)
        scratch = len(packed) + result.nbytes
        try:
            while self.used + scratch > self.budget:
                self._drop()
                self.evictions += 1
            with self._buffers(packed, result.nbytes) as (patterns, out):
                self.transfers += 1
                self.moved += len(packed)
                for i in range(0, len(data), self.block):
                    view = memoryview(data)[i:i+self.block+31]
                    before = self.uploads
                    buf = self._resident(view, scratch)
                    if self.uploads != before:
                        self.transfers += 1
                        self.moved += len(view)
                    self.peak = max(self.peak, self.used + scratch)
                    starts = min(self.block, len(view))
                    row = (i // self.block) % rows
                    event = self.kernel(d.queue, (lanes, len(keys)), None, buf, patterns,
                                        np.uint32(len(view)), np.uint32(starts), np.uint32(row), out)
                    self.launches += 1
                    if row + 1 < rows and i + self.block < len(data):
                        # Finish before the next cache eviction can release buf.
                        event.wait()
                        continue
                    filled = result[:row + 1]
                    d.cl.enqueue_copy(d.queue, filled, out, is_blocking=True)
                    self.transfers += 1
                    self.moved += filled.nbytes
                    for r, counts in enumerate(filled.sum(axis=2)):
                        limit = starts if r == row else self.block
                        for j, hits in enumerate(counts):
                            if int(hits) > limit:
                                raise RuntimeError('invalid result')
                            totals[j] += int(hits)
            return totals
        except Exception:
            self.disabled = True
            self.clear()
            raise

    @contextmanager
    def _buffers(self, packed, size):
        d = self.device
        pattern = d.upload(packed)
        try:
            out = d.cl.Buffer(d.ctx, d.cl.mem_flags.WRITE_ONLY, size)
            try:
                yield pattern, out
            finally:
                out.release()
        finally:
            pattern.release()


@dataclass(frozen=True)
class Profile:
    cpu: float
    device: float
    cpu_p95: float
    device_p95: float
    pairs: int
    workload: str = ''
    backend: str = ''
    measured: float = 0


def workload_id(data, keys):
    from hashlib import sha256
    digest = sha256(len(data).to_bytes(8, 'big'))
    digest.update(data)
    for key in keys:
        digest.update(bytes([len(key)]))
        digest.update(key)
    return digest.hexdigest()


def number(v):
    return type(v) in (float, int) and abs(v) < 1e15 and isfinite(v)


def prefer_device(p, psi, age):
    return (type(p) is Profile and type(p.pairs) is int and p.pairs >= 20
            and number(age) and 0 <= age <= 2 and number(psi) and 0 <= psi < 10
            and all(number(v) and v > 0 for v in (p.cpu, p.device, p.cpu_p95, p.device_p95))
            and p.cpu_p95 >= p.cpu and p.device_p95 >= p.device
            and p.device <= p.cpu * 0.85 and p.device_p95 <= p.cpu_p95 * 1.05)


def checkpoint(end, cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError('cancelled')
    if monotonic() >= end:
        raise TimeoutError('deadline expired')


def native(data, keys, end=float('inf'), cancel=None):
    validate(data, keys)
    counts = []
    for key in keys:
        start = hits = 0
        while True:
            checkpoint(end, cancel)
            index = data.find(key, start)
            if index < 0:
                break
            hits += 1
            start = index + 1
        counts.append(hits)
    checkpoint(end, cancel)
    return counts


def _batch(data, keys):
    engine = Batch(PoCL())
    try:
        return engine.many(data, keys)
    finally:
        engine.clear(strict=True)


def _child(sender, fn, args, cutoff, guard=None):
    try:
        # Spawn can outlast the deadline or the parent's last prelaunch sample.
        now = monotonic()
        if now >= cutoff or (guard is not None and not guard.permits_launch(now)):
            raise TimeoutError('worker launch expired')
        sender.send(fn(*args))
    except Exception:
        sender.send(None)
    finally:
        sender.close()


def isolated(fn, args, end, limit, cancel=None, heartbeat=None, *, guard=None):
    checkpoint(end, cancel)
    cutoff = min(end, monotonic() + limit)
    ctx = mp.get_context('spawn')
    receive, send = ctx.Pipe(False)
    child = None
    try:
        child = ctx.Process(target=_child, args=(send, fn, args, cutoff, guard))
        checkpoint(end, cancel)
        if monotonic() >= cutoff:
            return None
        if guard is not None:
            # spawn copies the updated guard on start, not at construction.
            heartbeat(before_start=True)
        # Process setup and a final sensor read can each consume the budget.
        checkpoint(end, cancel)
        if monotonic() >= cutoff:
            return None
        child.start()
        send.close()
        received = False
        while True:
            checkpoint(end, cancel)
            if heartbeat:
                heartbeat()
                checkpoint(end, cancel)
            remaining = cutoff - monotonic()
            if remaining <= 0:
                return None
            # A payload can arrive before worker finalizers run. Supervise
            # shutdown under the same deadline instead of trusting the pipe.
            if received:
                if child.exitcode is not None:
                    return value if child.exitcode == 0 else None
                child.join(min(remaining, 0.025))
            elif receive.poll(min(remaining, 0.025)):
                try:
                    value = receive.recv()
                except EOFError:
                    return None
                received = True
    finally:
        receive.close()
        send.close()
        if child is not None:
            if child.pid is not None:
                if child.is_alive():
                    child.kill()
                child.join(1)
                if child.is_alive():
                    raise RuntimeError('worker did not stop')
            child.close()


@contextmanager
def _supervision(limits, read_sample, end, cancel, *, approved):
    """One guarded launch. All reads and the final check share the caller's deadline."""
    from gpu_bridge.devices.lab_guard import Guard

    if approved is not True:
        raise PermissionError('explicit lab approval required')

    def sample():
        checkpoint(end, cancel)
        value = read_sample()
        checkpoint(end, cancel)
        return value

    guard = Guard(limits, opted_in=True)

    def monitor(*, before_start=False):
        guard.check(sample(), monotonic(), before_start=before_start)

    with guard.session(sample(), monotonic(), limits.budget, lambda: None):
        yield partial(isolated, end=end, limit=limits.duration, cancel=cancel,
                      heartbeat=monitor, guard=guard)
        monitor()
        checkpoint(end, cancel)


def execute(data, keys, *, profile=None, psi=None, age=None, trial_mode=False,
            worker=_batch, worker_limit=5, timeout=10, cancel=None, heartbeat=None):
    validate(data, keys)
    if not all(number(x) and x > 0 for x in (worker_limit, timeout)):
        raise ValueError('invalid timeout')
    end = monotonic() + timeout
    checkpoint(end, cancel)
    if trial_mode is not True and not (
            worker is _batch and prefer_device(profile, psi, age)
            and profile.backend == 'pocl-cpu-v1' and number(profile.measured)
            and 0 < profile.measured and 0 <= monotonic() - profile.measured <= 60
            and profile.workload == workload_id(data, keys)):

        return native(data, keys, end, cancel), 'native'
    result = isolated(worker, (data, keys), end, worker_limit, cancel, heartbeat)
    return _verify(result, data, keys, end, cancel)


def _verify(result, data, keys, end, cancel):
    expected = native(data, keys, end, cancel)
    verified = (type(result) is list and len(result) == len(expected)
                and all(type(v) is int for v in result) and result == expected)
    checkpoint(end, cancel)
    return expected, 'verified' if verified else 'retry'


def peak_rss_kib():
    try:
        with open('/proc/self/status', encoding='ascii', errors='replace') as status:
            for line in status:
                fields = line.split()
                if len(fields) == 3 and fields[0] == 'VmHWM:' and fields[2] == 'kB':
                    value = int(fields[1])
                    return value if value > 0 else None
    except (OSError, ValueError):
        pass
    return None


def _measure(path):
    start = monotonic()
    data = random.Random(1701).randbytes(1 << 20)
    engine = None if path == 'native' else Batch(PoCL())
    samples = []
    rows = []
    if path == 'warm':
        engine.many(data, (b'prefix',))
    initial = monotonic() - start
    previous = (engine.uploads, engine.transfers, engine.moved) if engine else (0, 0, 0)
    try:
        for i in range(20):
            tick = monotonic()
            keys = tuple(data[j:j+8+i%7] for j in range(i, len(data), 131072))
            if path == 'cold':
                engine.clear(strict=True)
            actual = engine.many(data, keys) if engine else native(data, keys)
            samples.append((monotonic() - tick) * 1000)
            rows.append(actual)
        current = (engine.uploads, engine.transfers, engine.moved) if engine else (0, 0, 0)
    finally:
        if engine:
            engine.clear(strict=True)
    elapsed = monotonic() - start
    metrics = dict(zip(('uploads', 'transfers', 'bytes'), (a-b for a, b in zip(current, previous))))
    metrics.update(median_ms=median(samples), p95_ms=sorted(samples)[18],
                   setup_ms=initial*1000, total_ms=elapsed*1000,
                   rss_kib=peak_rss_kib())
    return rows, metrics


def trial():
    result = {}
    expected = None
    for route in ('native', 'cold', 'warm'):
        measured = isolated(_measure, (route,), monotonic()+25, 24)
        if measured is None:
            raise RuntimeError('measurement failed')
        values, result[route] = measured
        if expected is not None and values != expected:
            raise RuntimeError('incorrect batch result')
        expected = values
    return result


def _bound(factory, identity, budget, data, keys):
    # An approved external adapter must bind before creating its context.
    with factory(identity) as device:
        if device.identity != identity:
            raise PermissionError('wrong binding')
        engine = Batch(device, budget=budget, block=min(262144, budget // 2))
        try:
            return engine.many(data, keys)
        finally:
            engine.clear(strict=True)


def trial_deadline(duration, deadline=None):
    if not number(duration) or duration <= 0 or (deadline is not None and not number(deadline)):
        raise ValueError('invalid trial deadline')
    end = monotonic() + duration
    return end if deadline is None else min(end, deadline)


def prepare_trial(data, keys, limits, approved, deadline):
    """Apply the same single-trial bounds before Linux lookup and direct use."""
    from gpu_bridge.devices.lab_guard import Limits, within_lab_limits

    if approved is not True or type(limits) is not Limits:
        raise PermissionError('approved isolated lab required')
    validate(data, keys)
    if not 0 < len(data) <= 1 << 20:
        raise ValueError('invalid trial size')
    if not within_lab_limits(limits) or limits.duration >= 5:
        raise ValueError('invalid single-trial limits')
    return trial_deadline(limits.duration, deadline)


def lab_trial(data, keys, *, factory, limits, read_sample, approved=False, cancel=None, deadline=None):
    """Single supervised trial. Requires a trusted adapter and independent approval."""
    end = prepare_trial(data, keys, limits, approved, deadline)
    worker = partial(_bound, factory, limits.device, limits.budget)
    with _supervision(limits, read_sample, end, cancel, approved=approved) as dispatch:
        result = dispatch(worker, (data, keys))
        return _verify(result, data, keys, end, cancel)
