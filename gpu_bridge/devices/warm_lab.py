"""Disposable-lab entry point. An external hard deadline is also required."""

from functools import partial
from time import monotonic

from gpu_bridge.compute.candidate import _supervision, checkpoint
from gpu_bridge.devices.lab_guard import Limits, within_lab_limits
from gpu_bridge.routing.warm import MAX, OPS, Job, NativeGroup, exact
from gpu_bridge.compute.warm_cl import Engine


def _worker(factory, slot, groups, end):
    with factory(slot) as dev:
        if dev.identity != slot:
            raise PermissionError("binding mismatch")
        engine = Engine(dev)
        try:
            rows = []
            for group in groups:
                checkpoint(end, None)
                rows.append(engine.run(group))
            return rows
        finally:
            engine.close()


def run(groups, *, limits, approved=False, cancel=None, factory=None, sample=None):
    if approved is not True or type(limits) is not Limits:
        raise PermissionError("approved isolated lab required")
    if not within_lab_limits(limits) or limits.budget < 8 << 20:
        raise ValueError("limits")
    end = monotonic() + limits.duration
    checkpoint(end, cancel)
    if type(groups) is not tuple or not 1 <= len(groups) <= 16:
        raise ValueError("groups")
    size = 0
    expected = []
    for group in groups:
        if type(group) is not tuple or not 1 <= len(group) <= 4:
            raise ValueError("group size")
        row = []
        refs = NativeGroup()
        for job in group:
            if type(job) is not Job or job.op not in OPS:
                raise ValueError("operation")
            size += job.device_bytes
            if size > MAX:
                raise ValueError("session size")
            checkpoint(end, cancel)
            row.append(refs.compute(job)[0])
        expected.append(row)
    checkpoint(end, cancel)
    if factory is None and sample is None:
        from gpu_bridge.devices.lab_linux import _bind, _slot, resolve

        _slot(limits.device)
        binding = resolve(limits.device)
        factory = partial(_bind, vendor=binding.provider.vendor)
        sample = binding.sample
    elif factory is None or sample is None:
        raise ValueError("incomplete test binding")
    with _supervision(limits, sample, end, cancel, approved=approved) as dispatch:
        actual = dispatch(_worker, (factory, limits.device, groups, end))
    verified = exact(actual, expected)
    checkpoint(end, cancel)
    # Value equality does not guarantee independent lists across groups.
    return expected, "verified" if verified else "native"
