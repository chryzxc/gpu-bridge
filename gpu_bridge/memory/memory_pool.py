"""Worker-owned, recoverable device storage. No discovery or implicit device use."""
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from time import monotonic

from gpu_bridge.memory.object_cache import ObjectCache
from gpu_bridge.compute.resident import KERNEL, _cpu
from gpu_bridge.devices.lab_guard import Guard, within_lab_limits

SCRATCH = 32 + 256 * 4  # one pattern and 256 uint counters


@dataclass(frozen=True)
class Ticket:
    key: object
    size: int
    digest: bytes


def _restore(ticket, reload):
    data = reload()
    if (type(data) is not bytes or len(data) != ticket.size
            or sha256(data).digest() != ticket.digest):
        raise ValueError('backing source changed')
    return data


class Pool:
    """Serialize all use of a private ObjectCache, including in-place scans."""

    def __init__(self, device, budget, *, reserve, available, dedicated=None):
        if (type(budget) is not int or not SCRATCH < budget <= 16 << 20
                or type(reserve) is not int or reserve <= 0 or not callable(available)
                or (dedicated is not None and not callable(dedicated))):
            raise ValueError('invalid pool policy')
        self._lock = Lock()
        self._cache = ObjectCache(device, budget - SCRATCH, reserve + SCRATCH)
        self._available = available
        self._dedicated = dedicated
        self._observed = None
        self._evicted = 0
        self._client_probe = None

    def _stop(self):
        self._cache.disabled = True
        self._cache.clear()
        self._observed = None

    def close(self):
        with self._lock:
            self._stop()

    def _refresh(self, extra=0):
        cache = self._cache
        self._observed = None
        if cache.disabled:
            self._stop()
            return None
        try:
            started = monotonic()
            free = self._available()
            if type(free) is not int or free < cache._reserve + extra:
                self._stop()
                return None
            for key, entry in list(cache._entries.items()):
                if (entry.expires <= started or (self._dedicated is not None
                        and self._dedicated(entry.buf) is not True)):
                    cache.evict(key)
                    self._evicted += 1
                    if cache.disabled:
                        return None
            if not 0 <= monotonic() - started <= .5:
                self._stop()
                return None
            if self._dedicated is not None:
                self._observed = started
            return free
        except Exception:
            self._stop()
            return None

    def refresh(self):
        with self._lock:
            self._refresh()

    def client_residency(self):
        """Optional observation only; never authorize a cache entry or dispatch."""
        with self._lock:
            if self._cache.disabled or self._client_probe is None:
                return None
            try:
                return self._client_probe()
            except Exception:
                self._stop()
                return None

    def stats(self):
        with self._lock:
            cache = self._cache
            fresh = self._observed is not None and 0 <= monotonic() - self._observed <= .5
            return dict(allocated_bytes=cache.used, entries=len(cache._entries),
                        dedicated_bytes=cache.used if fresh and not cache.disabled else None,
                        evictions=self._evicted, disabled=cache.disabled)

    def store(self, data, *, ttl=60):
        if type(data) is not bytes or not 0 < len(data) <= self._cache._budget:
            raise ValueError('invalid payload')
        ticket = Ticket(object(), len(data), sha256(data).digest())
        with self._lock:
            cache = self._cache
            free = self._refresh(len(data))
            if free is None:
                return None
            before = len(cache._entries)
            self._observed = None
            generation = cache.put(ticket.key, data, free=free, ttl=ttl)
            if generation is None:
                return None
            self._evicted += before + 1 - len(cache._entries)
            if self._refresh() is not None and ticket.key in cache._entries:
                return ticket
            return None

    def _lookup(self, ticket):
        if self._refresh() is not None:
            entry = self._cache._entries.get(ticket.key)
            if (entry is not None and entry.digest == ticket.digest
                    and entry.size == ticket.size and monotonic() < entry.expires):
                return entry
        return None

    def read(self, ticket, reload):
        with self._lock:
            if self._lookup(ticket) is not None:
                data = self._cache.get(ticket.key)
                if data is not None:
                    return data
        return _restore(ticket, reload)

    def count(self, ticket, needle, reload):
        """Candidate only: the supervisor must independently verify device counts."""
        if type(needle) is not bytes or not 1 <= len(needle) <= 32:
            raise ValueError('invalid pattern')
        with self._lock:
            entry = self._lookup(ticket)
            if entry is not None and len(needle) <= entry.size:
                starts = entry.size - len(needle) + 1
                try:
                    hits = self._cache._device.scan(entry.buf, needle, starts, min(256, starts))
                    if type(hits) is not int or not 0 <= hits <= starts:
                        raise ValueError('invalid device count')
                    if self._lookup(ticket) is entry:
                        self._cache._entries.move_to_end(ticket.key)
                        return 'device', hits
                except Exception:
                    self._stop()
        return 'cpu', _cpu(_restore(ticket, reload), needle, None)


class _BoundDevice:
    # Check again at dispatch: cache eviction, residency probes, allocation and
    # even imports may consume the remaining lab window.
    def __init__(self, binding, check):
        self._binding = binding
        self._check = check
        check()
        program = binding.cl.Program(binding.ctx, KERNEL)
        check()
        self._kernel = program.build().matches

    def upload(self, data):
        self._check(len(data))
        return self._binding.upload(data)

    def download(self, buf, size):
        out = bytearray(size)
        self._check()
        self._binding.cl.enqueue_copy(self._binding.queue, out, buf, is_blocking=True)
        return bytes(out)

    def scan(self, buf, needle, starts, lanes):
        import numpy as np
        binding = self._binding
        cl = binding.cl
        result = np.empty(lanes, dtype=np.uint32)
        self._check()
        pattern = binding.upload(needle)
        try:
            self._check()
            out = cl.Buffer(binding.ctx, cl.mem_flags.WRITE_ONLY, result.nbytes)
            try:
                self._check()
                self._kernel(binding.queue, (lanes,), None, buf, pattern,
                             np.uint32(len(needle)), np.uint32(starts), out)
                self._check()
                cl.enqueue_copy(binding.queue, result, out, is_blocking=True)
                return int(result.sum())
            finally:
                out.release()
        finally:
            pattern.release()


def lab_pool(binding, limits, sample, *, approved=False, dedicated=None, client=None):
    """Inside an already supervised lab worker only. Never bind a device here."""
    if (approved is not True or not within_lab_limits(limits)
            or binding.identity != limits.device):
        raise PermissionError('approved matching lab binding required')
    if client is not None:
        from gpu_bridge.memory.residency import client_reader
        read_client = client_reader(limits.device, client)
    guard = Guard(limits, opted_in=True)
    first = sample()
    guard.start(first, monotonic(), limits.budget)

    def available():
        reading = sample()
        guard.check(reading, monotonic())
        return reading.free

    def check(extra=0):
        if available() < limits.reserve + SCRATCH + extra:
            raise PermissionError('insufficient lab headroom')

    backend = _BoundDevice(binding, check)
    available()
    pool = Pool(backend, limits.budget, reserve=limits.reserve, available=available,
                dedicated=dedicated)
    if client is not None:
        def observe():
            check()
            started = monotonic()
            reading = read_client()
            check()
            if not 0 <= monotonic() - started <= limits.max_age:
                return None
            return reading

        pool._client_probe = observe
    return pool
