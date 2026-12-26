"""Disposable-lab entry point. An external hard deadline is also required."""

from functools import partial
from time import monotonic

from candidate import checkpoint, isolated, number
from lab_guard import Guard, Limits
from warm import MAX, OPS, Job, exact, native
from warm_cl import Engine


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
    if not (
        number(limits.duration)
        and 0 < limits.duration <= 5
        and number(limits.ceiling)
        and 0 < limits.ceiling <= 65
        and number(limits.max_age)
        and 0 < limits.max_age <= 0.5
        and type(limits.reserve) is int
        and limits.reserve >= 2 << 30
        and type(limits.budget) is int
        and 8 << 20 <= limits.budget <= 16 << 20
    ):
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
        for job in group:
            if type(job) is not Job or job.op not in OPS:
                raise ValueError("operation")
            size += len(job.data) + len(job.other) + sum(map(len, job.keys))
            if job.op == "resize":
                size += 4 * job.dims[2] * job.dims[3]
            if size > MAX:
                raise ValueError("session size")
            checkpoint(end, cancel)
            row.append(native(job))
        expected.append(row)
    checkpoint(end, cancel)
    if factory is None and sample is None:
        from lab_linux import _bind, _slot, resolve

        _slot(limits.device)
        binding = resolve(limits.device)
        factory = partial(_bind, vendor=binding.provider.vendor)
        sample = binding.sample
    elif factory is None or sample is None:
        raise ValueError("incomplete test binding")
    guard = Guard(limits, opted_in=True)

    def monitor():
        checkpoint(end, cancel)
        guard.check(sample(), monotonic())

    with guard.session(sample(), monotonic(), limits.budget, lambda: None):
        monitor()
        actual = isolated(
            _worker,
            (factory, limits.device, groups, end),
            end,
            limits.duration,
            cancel,
            monitor,
        )
        monitor()
    checkpoint(end, cancel)
    return (actual, "verified") if exact(actual, expected) else (expected, "native")
