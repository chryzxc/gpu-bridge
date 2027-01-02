"""One supervised child per bounded lab session. No client-supplied device selection."""

import multiprocessing as mp
from contextlib import contextmanager, nullcontext
from threading import Event, Lock, Thread
from time import monotonic

from gpu_bridge.devices.lab_guard import Guard, Limits
from gpu_bridge.devices.telemetry import PCI, _counter, resolve
from gpu_bridge.routing.warm import MAX

GPU_TEMP_LIMIT = 65
GPU_SAMPLE_AGE = 0.5


def _start_child(target, pipe, backend, slot, deadline, guard):
    # The spawned copy contains the final prelaunch check, not later heartbeats.
    now = monotonic()
    if now >= deadline or (backend == "gpu" and (guard is None or not guard.permits_launch(now))):
        pipe.close()
        return
    try:
        if not pipe.poll(max(0, deadline - now)) or pipe.recv_bytes() != b"G":
            pipe.close()
            return
    except (EOFError, OSError):
        pipe.close()
        return
    now = monotonic()
    if now >= deadline or (backend == "gpu" and (guard is None or not guard.permits_launch(now))):
        pipe.close()
        return
    target(pipe, backend, slot)


def child(pipe, backend, slot):
    from gpu_bridge.compute.warm_cl import Engine

    if backend == "pocl":
        from gpu_bridge.compute.resident import PoCL

        context = nullcontext(PoCL())
    else:
        from gpu_bridge.devices.lab_linux import _bind

        address, vendor = slot
        context = _bind(address, vendor=vendor)
    with context as dev:
        if backend == "gpu" and dev.identity != address:
            raise PermissionError("device mismatch")
        engine = Engine(dev)
        try:
            pipe.send("ready")
            while (jobs := pipe.recv()) is not None:
                rows = engine.run(jobs)
                search = engine.search
                pipe.send(
                    (
                        rows,
                        search.uploads if search else 0,
                        search.launches if search else 0,
                    )
                )
        finally:
            engine.close()


class GPUAllowance:
    """One dispatch writer; snapshots are also read by status clients."""

    GROUP_LIMIT = 16

    def __init__(self):
        self._bytes = MAX
        self._groups = self.GROUP_LIMIT
        self._lock = Lock()

    def remaining(self):
        with self._lock:
            return {"bytes_left": self._bytes, "groups_left": self._groups}

    def _fits(self, size):
        return self._groups > 0 and 0 < size <= self._bytes

    def fits(self, size):
        with self._lock:
            return self._fits(size)

    def charge(self, jobs, *, commit=nullcontext):
        # Recheck the actual group before IPC. Never refund an attempted send.
        size = sum(j.device_bytes for j in jobs)
        with self._lock:
            if not self._fits(size):
                raise ValueError("session budget")
            # The debit commits dispatch. Only enter the worker's state lock
            # after waiting for any status reader, and release both before IPC.
            with commit():
                self._bytes -= size
                self._groups -= 1


class Worker:
    def __init__(self, backend, slot, end, target, timeout):
        self.backend, self.slot, self.end = backend, slot, end
        self.target, self.timeout = target, timeout
        self.process = self.pipe = self.watch = self.timer = None
        self.deadline = end
        self.stopped = Event()
        self.cancelled = Event()
        self.gate = Lock()
        self._state = Lock()
        self.fault = Event()
        self.starts = self.uploads = self.launches = 0
        self.budget = GPUAllowance() if backend == "gpu" else None
        self.busy = self.temp = self.sample_at = None

    def _publish_sample(self, sample):
        with self._state:
            # The optional busy counter belongs to this read cycle only.
            self.temp, self.sample_at, self.busy = sample.temp, sample.at, None

    def telemetry(self):
        """Read the latest usable sample without polling or changing worker state."""
        with self._state:
            now = monotonic()
            if (
                self.backend != "gpu" or self.cancelled.is_set() or self.stopped.is_set()
                or self.fault.is_set() or self._stale(now)
                or now >= min(self.end, self.deadline)
            ):
                return None, None
            return self.temp, self.busy

    def _monitor(self, guard, binding):
        try:
            while not self.stopped.wait(0.04):
                sample = binding.sample()
                guard.check(sample, monotonic())
                self._publish_sample(sample)
                try:
                    busy = _counter(PCI / self.slot / "gpu_busy_percent")
                except (OSError, ValueError):
                    pass  # Optional metric; this cycle already cleared it.
                else:
                    if 0 <= busy <= 100:
                        with self._state:
                            self.busy = busy
                if monotonic() >= self.end:
                    return
        except Exception:  # noqa: BLE001 - fail closed on telemetry loss
            self.abort()

    def _kill(self):
        proc = self.process
        if proc is not None and proc.pid is not None and proc.is_alive():
            try:
                proc.kill()
            except ProcessLookupError:
                pass  # The monitor and cancellation can race a natural exit.

    def _mark_cancelled(self):
        with self._state:
            self.cancelled.set()

    def cancel(self):
        self._mark_cancelled()
        # Dispatch takes gate -> allowance -> state. Drop state before trying
        # gate; the watchdog can kill the child even if send is blocked.
        if self.gate.acquire(blocking=False):
            try:
                self._kill()
            finally:
                self.gate.release()

    def _stale(self, now=None):
        if self.backend != "gpu":
            return False
        at = self.sample_at
        if at is None:
            return True
        # Unlocked watchdog readers must fetch the sample before the clock.
        if now is None:
            now = monotonic()
        return not 0 <= now - at <= GPU_SAMPLE_AGE

    @contextmanager
    def _checked(self, *, before_sample=False):
        with self._state:
            if (
                self.cancelled.is_set()
                or self.stopped.is_set()
                or monotonic() >= self.end
                or self.fault.is_set()
            ):
                raise TimeoutError()
            # A reply buffered in the pipe can outlive its sender. Check at
            # the debit as well as after receive; no refund after commitment.
            proc = self.process
            if proc is not None and proc.pid is not None and not proc.is_alive():
                self.fault.set()
                raise RuntimeError("worker exited")
            # Do not rely on the watchdog thread being scheduled between calls.
            if monotonic() < self.deadline and (before_sample or not self._stale()):
                yield
                return
            self.fault.set()
        self._kill()
        raise TimeoutError("worker deadline or stale telemetry")

    def check(self, *, before_sample=False):
        with self._checked(before_sample=before_sample):
            pass

    def acceptance(self):
        """Serialize a whole batch's acceptance with cancellation and faults."""
        return self._checked()

    def abort(self):
        with self._state:
            self.fault.set()
        self._kill()

    def _deadline(self):
        # Remain independent of device reads and potentially blocked pipe I/O.
        while not self.stopped.wait(0.01):
            now = monotonic()
            # A blocked pipe send can still hold gate when cancel() is called.
            if self.cancelled.is_set() or now >= self.end:
                self._mark_cancelled()
                self._kill()
                return
            if now >= self.deadline or self._stale():
                self.abort()
                return

    def _receive(self, deadline):
        while monotonic() < deadline:
            self.check()
            if self.pipe.poll(0.02):
                reply = self.pipe.recv()
                self.check()
                if monotonic() < deadline:
                    return reply
                break
        raise TimeoutError("session deadline or telemetry fault")

    def start(self):
        deadline = min(self.end, monotonic() + self.timeout)
        self.deadline = deadline
        other = None
        try:
            self.check(before_sample=True)
            ctx = mp.get_context("spawn")
            self.check(before_sample=True)
            slot = guard = None
            if self.backend == "gpu":
                binding = resolve(self.slot)
                self.check(before_sample=True)
                slot = (self.slot, binding.provider.vendor)
                limits = Limits(self.slot, GPU_TEMP_LIMIT, GPU_SAMPLE_AGE, 8 << 20, 2 << 30, 4)
                guard = Guard(limits, opted_in=True)
                sample = binding.sample()
                guard.start(sample, monotonic(), limits.budget)
                self._publish_sample(sample)
                self.watch = Thread(
                    target=self._monitor, args=(guard, binding), daemon=True
                )
            self.check()
            self.pipe, other = ctx.Pipe()
            self.process = ctx.Process(
                target=_start_child,
                args=(self.target, other, self.backend, slot, deadline, guard),
                daemon=True,
            )
            with self.gate:
                self.check()
                if self.backend == "gpu":
                    # Setup can consume the spare memory or the startup budget.
                    # Leave the state lock free for cancellation during the read.
                    sample = binding.sample()
                    guard.check(sample, monotonic(), before_start=True)
                    self._publish_sample(sample)
                    self.check()
                self.process.start()
                other.close()
                other = None
                self.starts += 1
                # Cancellation can run while spawn holds gate. Grant only
                # after checking state again, serialized with cancellation.
                with self._checked():
                    self.pipe.send_bytes(b"G")
            self.check()
            self.timer = Thread(target=self._deadline, daemon=True)
            self.timer.start()
            if self.watch:
                self.watch.start()
            if self._receive(deadline) != "ready":
                raise RuntimeError("worker startup")
            self.deadline = self.end
        except Exception:
            with self._state:
                if not self.cancelled.is_set():
                    self.fault.set()
            self.close()
            raise
        finally:
            if other is not None:
                other.close()

    def run(self, jobs):
        if self.fault.is_set() or self.stopped.is_set() or monotonic() >= self.end:
            raise TimeoutError()
        deadline = min(self.end, monotonic() + self.timeout)
        self.deadline = deadline
        with self.gate:
            self.check()
            if self.budget is not None:
                self.budget.charge(jobs, commit=self._checked)
            self.pipe.send(jobs)
        rows, self.uploads, self.launches = self._receive(deadline)
        self.deadline = self.end
        return rows

    def close(self):
        proc = self.process
        if self.pipe is None or self.stopped.is_set():
            return
        if proc is not None and proc.pid is not None:
            if (
                proc.is_alive()
                and not self.fault.is_set()
                and not self.cancelled.is_set()
            ):
                try:
                    self.pipe.send(None)
                except OSError:
                    pass
                proc.join(0.1)
            if proc.is_alive():
                self._kill()
                proc.join(0.2)
        with self._state:
            self.stopped.set()
        self.pipe.close()
        if self.timer and self.timer.ident:
            self.timer.join(0.1)
        if self.watch and self.watch.ident:
            self.watch.join(0.15)
