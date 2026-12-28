"""Volatile, single-owner cache. The caller always keeps the source bytes."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from time import monotonic
from typing import Any

from gpu_bridge.compute.resident import PoCL as _PoCL


class PoCL(_PoCL):
    """CPU only. Inherited upload copies synchronously with COPY_HOST_PTR."""

    def download(self, buf, size):
        out = bytearray(size)
        self.cl.enqueue_copy(self.queue, out, buf, is_blocking=True)
        return bytes(out)


@dataclass
class _Entry:
    size: int
    generation: int
    expires: float
    digest: bytes
    buf: Any = None


class ObjectCache:
    def __init__(self, device, budget, reserve=0):
        if (type(budget) is not int or not 0 < budget <= 16 << 20
                or type(reserve) is not int or reserve < 0):
            raise ValueError('invalid byte limits')
        self._device = device
        self._budget = budget
        self._reserve = reserve
        self._entries = OrderedDict()
        self._lock = Lock()
        self._generation = 0
        self.used = 0
        self.disabled = False

    def _drop(self, key):
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        self.used -= entry.size
        if entry.buf is not None:
            try:
                entry.buf.release()
            except Exception:
                self.disabled = True
        return True

    def _drain(self):
        while self._entries:
            self._drop(next(iter(self._entries)))

    def clear(self):
        with self._lock:
            self._drain()

    def evict(self, key):
        with self._lock:
            removed = self._drop(key)
            if self.disabled:
                self._drain()
            return removed

    def put(self, key, data, *, free, ttl=60):
        """Return a positive generation or None. A replacement retires the old key."""
        if type(data) is not bytes:
            raise ValueError('expected immutable bytes')
        size = len(data)
        with self._lock:
            self._drop(key)
            if self.disabled or type(free) is not int or free < self._reserve + size:
                self._drain()
                return None
            if (not 0 < size <= self._budget or type(ttl) not in (int, float)
                    or not 0 < ttl < float('inf')):
                return None
            now = monotonic()
            try:
                expires = now + ttl
            except OverflowError:
                return None
            for other, entry in list(self._entries.items()):
                if entry.expires <= now:
                    self._drop(other)
            while self.used + size > self._budget or len(self._entries) >= 1024:
                self._drop(next(iter(self._entries)))
            if self.disabled:
                self._drain()
                return None

            # No reader or eviction can observe an unfinished upload.
            self._generation += 1
            entry = _Entry(size, self._generation, expires, sha256(data).digest())
            self._entries[key] = entry
            self.used += size
            try:
                entry.buf = self._device.upload(data)
                if entry.buf is None:
                    raise RuntimeError('missing buffer')
            except BaseException as error:
                self.disabled = True
                self._drain()
                if not isinstance(error, Exception):
                    raise
                return None
            if monotonic() >= expires:
                self._drop(key)
                if self.disabled:
                    self._drain()
                return None
            return entry.generation

    def get(self, key, *, generation=None):
        """Copy and verify before publishing; never lend out a device handle."""
        with self._lock:
            entry = self._entries.get(key)
            if self.disabled or entry is None:
                return None
            if generation is not None and (type(generation) is not int
                                           or generation != entry.generation):
                return None
            if monotonic() < entry.expires:
                try:
                    data = self._device.download(entry.buf, entry.size)
                    if (type(data) is not bytes or len(data) != entry.size
                            or sha256(data).digest() != entry.digest):
                        raise ValueError('invalid download')
                except BaseException as error:
                    self.disabled = True
                    self._drain()
                    if not isinstance(error, Exception):
                        raise
                    return None
                if monotonic() < entry.expires:
                    self._entries.move_to_end(key)
                    return data
            self._drop(key)
            if self.disabled:
                self._drain()
            return None
