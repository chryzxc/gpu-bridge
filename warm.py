"""Application-neutral bounded queue. No device access on import or by default."""

import zlib
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Lock, Thread
from time import monotonic, perf_counter_ns

MAX = 1 << 20
OPS = ("diff", "resize", "sum", "search")


@dataclass(frozen=True)
class Job:
    op: str
    data: bytes
    other: bytes = b""
    keys: tuple = ()
    dims: tuple = ()

    def __post_init__(self):
        if (
            type(self.op) is not str
            or self.op not in OPS + ("compress", "decompress")
            or type(self.data) is not bytes
            or not 0
            < len(self.data)
            <= (MAX + 1024 if self.op == "decompress" else MAX)
            or type(self.other) is not bytes
            or type(self.keys) is not tuple
            or type(self.dims) is not tuple
        ):
            raise ValueError("invalid operation or payload")
        if self.op == "diff":
            if len(self.data) % 4 or len(self.data) != len(self.other):
                raise ValueError("expected equal packed RGBA buffers")
        elif self.other:
            raise ValueError("unexpected second buffer")
        if self.op == "resize":
            if len(self.dims) != 4 or any(
                type(x) is not int or not 1 <= x <= 65535 for x in self.dims
            ):
                raise ValueError("invalid dimensions")
            w, h, x, y = self.dims
            if w * h * 4 != len(self.data) or x * y * 4 > MAX:
                raise ValueError("image size")
        elif self.dims:
            raise ValueError("unexpected dimensions")
        if self.op == "search":
            if not 1 <= len(self.keys) <= 16 or any(
                type(k) is not bytes or not 1 <= len(k) <= 32 for k in self.keys
            ):
                raise ValueError("invalid patterns")
        elif self.keys:
            raise ValueError("unexpected patterns")

    @property
    def device_bytes(self):
        """Logical input plus resized output; cache hits count in full."""
        size = len(self.data) + len(self.other) + sum(map(len, self.keys))
        if self.op == "resize":
            size += 4 * self.dims[2] * self.dims[3]
        return size


def discover(kind, data, other=b"", keys=(), dims=()):
    if kind == "auto":
        if sum(map(bool, (other, keys, dims))) != 1:
            raise ValueError("ambiguous operation")
        kind = "diff" if other else "search" if keys else "resize"
    aliases = {
        "frame": "resize",
        "image": "resize",
        "screenshot": "diff",
        "bytes": "sum",
        "text": "search",
    }
    return Job(aliases.get(kind, kind), data, other, keys, dims)


def native(j):
    a = j.data
    if j.op == "sum":
        return sum(a)
    if j.op == "compress":
        return zlib.compress(a)
    if j.op == "decompress":
        z = zlib.decompressobj()
        out = z.decompress(a, MAX + 1)
        if len(out) > MAX or not z.eof or z.unused_data:
            raise ValueError("invalid stream")
        return out
    if j.op == "diff":
        if a == j.other:
            return 0
        return sum(
            x != y
            for x, y in zip(memoryview(a).cast("I"), memoryview(j.other).cast("I"))
        )
    if j.op == "resize":
        w, h, x, y = j.dims
        if (w, h) == (x, y):
            return a
        out = bytearray(4 * x * y)
        for i in range(x * y):
            p = 4 * ((i // x * h // y) * w + (i % x) * w // x)
            out[4 * i : 4 * i + 4] = a[p : p + 4]
        return bytes(out)
    # Short patterns without a proper prefix that is also a suffix
    # cannot overlap. Count them in C; scan each other distinct key once.
    counts = {}
    overlapping = []
    for key in dict.fromkeys(j.keys):
        if len(key) > len(a):
            counts[key] = 0
        elif any(key.startswith(key[i:]) for i in range(1, len(key))):
            overlapping.append(key)
        else:
            counts[key] = a.count(key)
    if overlapping:
        from candidate import native as search

        counts.update(zip(overlapping, search(a, tuple(overlapping)), strict=True))
    return [counts[key] for key in j.keys]


def qualify(pairs):
    return len(pairs) >= 3 and all(
        type(a) is int and type(b) is int and 0 < b * 5 < a * 4 for a, b in pairs
    )


class Policy:
    def __init__(self):
        self.times = {}

    def key(self, j):
        return (j.op, len(j.data).bit_length(), j.dims, tuple(map(len, j.keys)))

    def record(self, j, cpu, device):
        k = self.key(j)
        if k not in self.times and len(self.times) >= 256:
            self.times.pop(next(iter(self.times)))
        self.times.setdefault(k, deque(maxlen=5)).append((cpu, device))

    def use(self, j):
        return qualify(self.times.get(self.key(j), ()))

    def explore(self, j):
        samples = self.times.get(self.key(j), ())
        return len(samples) < 3 and all(b * 5 < a * 4 for a, b in samples)


def exact(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is list:
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


class JobFuture(Future):
    """Read receipt after result() succeeds; it never aliases router history."""

    def __init__(self):
        super().__init__()
        self.receipt = {}


class Router:
    def __init__(
        self,
        factory=None,
        *,
        calibrate=False,
        idle=0.25,
        retain=False,
        cancelled=None,
        fault=None,
        end=float("inf"),
        fits=None,
    ):
        self.fits, self.fault = fits, fault
        self.cancelled, self.end = cancelled, end
        self.retain = retain
        if not 0.01 <= idle <= 1:
            raise ValueError("idle")
        self.factory, self.calibrate, self.idle = factory, calibrate, idle
        self.policy = Policy()
        self.history = deque(maxlen=256)
        self.q, self.lock = Queue(16), Lock()
        self.closed = self.failed = False
        self.engine = None
        self.thread = Thread(target=self._serve, daemon=True)
        self.thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def submit(self, j, *, source="app"):
        if type(j) is not Job or type(source) is not str or not 1 <= len(source) <= 64:
            raise ValueError("job")
        f = JobFuture()
        with self.lock:
            if self.closed:
                raise RuntimeError("closed")
            self.q.put_nowait((j, f, source, perf_counter_ns()))
        return f

    def close(self, timeout=None):
        with self.lock:
            self.closed = True
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise TimeoutError("router shutdown deadline")

    def _release(self):
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:  # noqa: BLE001 - isolate individual request errors
                self.failed = True
            self.engine = None

    def _serve(self):
        try:
            while not self.closed or not self.q.empty():
                try:
                    group = [self.q.get(timeout=self.idle)]
                except Empty:
                    if not self.retain:
                        self._release()
                    continue
                # Only wait for peers when the first job can use the device.
                reason = self._reason(group[0][0])
                wait = 0.004 if reason in ("qualified", "calibration") else 0.0
                end = min(self.end, monotonic() + wait)
                while len(group) < 4:
                    try:
                        group.append(self.q.get(timeout=max(0, end - monotonic())))
                    except Empty:
                        break
                group = [t for t in group if not t[1].cancelled()]
                try:
                    self._process(group)
                except Exception as exc:  # noqa: BLE001 - fail closed on backend errors
                    self.failed = True
                    self._release()
                    for _, f, _, _ in group:
                        if not f.done():
                            f.set_exception(exc)
        finally:
            self._release()

    def _stopped(self):
        return monotonic() >= self.end or (
            self.cancelled is not None and self.cancelled.is_set()
        )

    def _disabled(self):
        # A supervisor can fault between calls. Retire the engine on the
        # router thread rather than dispatching just to rediscover the fault.
        if not self.failed and self.fault is not None and self.fault.is_set():
            self.failed = True
            self._release()
        return self.failed

    def _reason(self, j, selected_bytes=0, result=None):
        if self._stopped():
            return "stopped"
        if self._disabled():
            return "fault"
        if self.factory is None or j.op not in OPS:
            return "native-only"
        if self.fits is not None:
            try:
                if not self.fits(selected_bytes + j.device_bytes):
                    return "budget"
            except Exception:  # noqa: BLE001 - keep the native queue alive
                self.failed = True
                self._release()
                return "fault"
        # Known answers neither consume a dispatch nor train a timing bucket.
        if (
            (j.op == "diff" and (j.data == j.other if result is None else result == 0))
            or (j.op == "resize" and j.dims[:2] == j.dims[2:])
            or (j.op == "search" and all(len(key) > len(j.data) for key in j.keys))
        ):
            return "shortcut"
        if self.policy.use(j):
            return "qualified"
        if self.calibrate and self.policy.explore(j):
            return "calibration"
        return "not-faster"

    def _process(self, group):
        pending = []
        selected_bytes = 0
        for j, f, source, stamp in group:
            if not f.set_running_or_notify_cancel():
                continue
            if monotonic() >= self.end:
                f.set_exception(TimeoutError("session expired"))
                continue
            start = perf_counter_ns()
            try:
                result = native(j)
            except Exception as e:  # noqa: BLE001 - propagate through future
                f.set_exception(e)
                continue
            cpu = perf_counter_ns() - start
            record = {"op": j.op, "bytes": len(j.data), "cpu_ns": cpu, "route": "cpu"}
            record["queue_ns"] = start - stamp
            # Only this thread dispatches. Skip an oversized peer, but let
            # smaller jobs in this same batch use the remaining allowance.
            reason = self._reason(j, selected_bytes, result)
            record["reason"] = reason
            if reason in ("qualified", "calibration"):
                pending.append((j, f, result, record, stamp))
                selected_bytes += j.device_bytes
            else:
                self._finish(f, result, record, stamp)
        if not pending:
            return
        if self._stopped():
            self._native_batch(pending, "stopped")
            return
        if self._disabled():
            self._native_batch(pending, "fault")
            return
        start = perf_counter_ns()
        try:
            cold = self.engine is None
            if cold:
                self.engine = self.factory()
            if self._stopped():
                raise TimeoutError("stopped during startup")
            actual = self.engine.run([t[0] for t in pending])
            elapsed = perf_counter_ns() - start
            if not exact(actual, [t[2] for t in pending]):
                raise ValueError("mismatch")
            if self.fault is not None and self.fault.is_set():
                raise RuntimeError("worker fault during dispatch")
        except Exception as exc:  # noqa: BLE001 - fail closed on backend errors
            stopped = self._stopped()
            if not stopped:
                self.failed = True
            self._release()
            if stopped:
                self._native_batch(pending, "stopped")
            else:
                self._native_batch(pending, "fallback", fallback=type(exc).__name__)
            return
        # A reply racing stop must not qualify a route or get a verified receipt.
        if self._stopped():
            self._release()
            self._native_batch(pending, "stopped")
            return
        # A single dispatch is one observation, not four independent wins.
        # Compare the whole dispatch against the fastest reference per bucket.
        if not (cold and self.retain):
            samples: dict[tuple, tuple[Job, int]] = {}
            for job, _, _, record, _ in pending:
                key = self.policy.key(job)
                cpu_ns = record["cpu_ns"]
                if isinstance(cpu_ns, int) and (key not in samples or cpu_ns < samples[key][1]):
                    samples[key] = (job, cpu_ns)
            for job, cpu_ns in samples.values():
                self.policy.record(job, cpu_ns, elapsed)
        for (j, f, _, rec, stamp), value in zip(pending, actual):
            rec.update(
                route="verified", batch=len(actual), cold=cold, device_ns=elapsed
            )
            self._finish(f, value, rec, stamp)

    def _native_batch(self, pending, reason, **details):
        for _, f, result, record, stamp in pending:
            record.update(reason=reason, **details)
            self._finish(f, result, record, stamp)

    def _finish(self, f, result, rec, stamp):
        rec["total_ns"] = perf_counter_ns() - stamp
        f.receipt = rec.copy()
        self.history.append(rec)
        f.set_result(result)
