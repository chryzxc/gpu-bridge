"""One supervised child per bounded lab session. No client-supplied device selection."""

import multiprocessing as mp
from contextlib import nullcontext
from threading import Event, Lock, Thread
from time import monotonic

from lab_guard import Guard, Limits
from telemetry import PCI, _counter, resolve
from warm import MAX


def child(pipe, backend, slot):
    from warm_cl import Engine

    if backend == "pocl":
        from resident import PoCL

        context = nullcontext(PoCL())
    else:
        from lab_linux import _bind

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


class Worker:
    def __init__(self, backend, slot, end, target, timeout):
        self.backend, self.slot, self.end = backend, slot, end
        self.target, self.timeout = target, timeout
        self.process = self.watch = self.timer = None
        self.deadline = end
        self.stopped = Event()
        self.cancelled = Event()
        self.gate = Lock()
        self.fault = Event()
        self.starts = self.uploads = self.launches = self.used = self.calls = 0
        self.busy = self.temp = None

    def _monitor(self, guard, binding):
        try:
            while not self.stopped.wait(0.04):
                sample = binding.sample()
                guard.check(sample, monotonic())
                self.temp, self.sample_at = sample.temp, sample.at
                try:
                    busy = _counter(PCI / self.slot / "gpu_busy_percent")
                    self.busy = busy if 0 <= busy <= 100 else None
                except (OSError, ValueError):
                    self.busy = None
                if monotonic() >= self.end:
                    return
        except Exception:  # noqa: BLE001 - fail closed on telemetry loss
            self.abort()

    def cancel(self):
        self.cancelled.set()
        with self.gate:
            if (
                self.process is not None
                and self.process.pid is not None
                and self.process.is_alive()
            ):
                self.process.kill()

    def check(self):
        if self.cancelled.is_set() or monotonic() >= self.end or self.fault.is_set():
            raise TimeoutError()

    def abort(self):
        self.fault.set()
        if self.process.is_alive():
            self.process.kill()

    def _deadline(self):
        # Remain independent of device reads and potentially blocked pipe I/O.
        while not self.stopped.wait(0.01):
            now = monotonic()
            if now >= self.end:
                self.cancelled.set()
                if self.process.is_alive():
                    self.process.kill()
                return
            if now >= self.deadline or (
                self.backend == "gpu" and now - self.sample_at > 0.5
            ):
                self.abort()
                return

    def _receive(self, deadline):
        while not self.fault.is_set() and monotonic() < deadline:
            if self.pipe.poll(0.02):
                reply = self.pipe.recv()
                if not self.fault.is_set() and monotonic() < deadline:
                    return reply
                break
        raise TimeoutError("session deadline or telemetry fault")

    def start(self):
        self.check()
        ctx = mp.get_context("spawn")
        slot = None
        if self.backend == "gpu":
            binding = resolve(self.slot)
            slot = (self.slot, binding.provider.vendor)
            guard = Guard(
                Limits(self.slot, 65, 0.5, 8 << 20, 2 << 30, 4), opted_in=True
            )
            sample = binding.sample()
            guard.start(sample, monotonic(), 8 << 20)
            self.temp, self.sample_at = sample.temp, sample.at
            self.watch = Thread(
                target=self._monitor, args=(guard, binding), daemon=True
            )
        if monotonic() >= self.end:
            raise TimeoutError()
        self.pipe, other = ctx.Pipe()
        self.process = ctx.Process(
            target=self.target, args=(other, self.backend, slot), daemon=True
        )
        deadline = min(self.end, monotonic() + self.timeout)
        try:
            with self.gate:
                self.check()
                self.process.start()
                other.close()
                self.starts += 1
            self.timer = Thread(target=self._deadline, daemon=True)
            self.timer.start()
            if self.watch:
                self.watch.start()
            if self._receive(deadline) != "ready":
                raise RuntimeError("worker startup")
        except Exception:
            self.fault.set()
            self.close()
            raise
        finally:
            other.close()

    def run(self, jobs):
        if self.fault.is_set() or self.stopped.is_set() or monotonic() >= self.end:
            raise TimeoutError()
        self.used += sum(
            len(j.data)
            + len(j.other)
            + sum(map(len, j.keys))
            + (4 * j.dims[2] * j.dims[3] if j.dims else 0)
            for j in jobs
        )
        self.calls += 1
        if self.backend == "gpu" and (self.used > MAX or self.calls > 16):
            raise ValueError("session budget")
        deadline = min(self.end, monotonic() + self.timeout)
        self.deadline = deadline
        with self.gate:
            self.check()
            self.pipe.send(jobs)
        rows, self.uploads, self.launches = self._receive(deadline)
        self.deadline = self.end
        return rows

    def close(self):
        proc = self.process
        if proc is None or self.stopped.is_set():
            return
        if proc.pid is not None:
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
                proc.kill()
                proc.join(0.2)
        self.stopped.set()
        self.pipe.close()
        if self.timer and self.timer.ident:
            self.timer.join(0.1)
        if self.watch and self.watch.ident:
            self.watch.join(0.15)
