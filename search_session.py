"""One bounded session, one supervised child, multiple immutable search batches."""
from time import monotonic

from candidate import Batch, checkpoint, isolated, native, number, validate
from lab_guard import Guard, Limits


def prepare(batches, limits, approved, cancel):
    if approved is not True or type(limits) is not Limits:
        raise PermissionError('approved isolated lab required')
    if not (number(limits.duration) and 0 < limits.duration <= 5
            and type(limits.budget) is int and 32768 <= limits.budget <= 16 << 20
            and number(limits.max_age) and 0 < limits.max_age <= .5
            and number(limits.ceiling) and 0 < limits.ceiling <= 65
            and type(limits.reserve) is int and limits.reserve >= 2 << 30):
        raise ValueError('invalid session limits')
    end = monotonic() + limits.duration
    checkpoint(end, cancel)
    if type(batches) is not tuple or not 1 <= len(batches) <= 16:
        raise ValueError('expected 1-16 batches')
    size = 0
    for batch in batches:
        if type(batch) is not tuple or not 1 <= len(batch) <= 16:
            raise ValueError('expected 1-16 jobs per batch')
        for job in batch:
            if type(job) is not tuple or len(job) != 2:
                raise ValueError('expected a source and patterns')
            validate(*job)
            size += len(job[0])
            if not job[0] or size > 1 << 20:
                raise ValueError('invalid cumulative source size')
    return end


def _block_size(limits):
    return min(262144, limits.budget // 2)


def _worker(factory, limits, batches, end):
    with factory(limits.device) as device:
        if device.identity != limits.device:
            raise PermissionError('wrong binding')
        engine = Batch(device, budget=limits.budget, block=_block_size(limits))
        rows = []
        try:
            for batch in batches:
                row = []
                for data, keys in batch:
                    checkpoint(end, None)
                    row.append(engine.many(data, keys))
                rows.append(row)
        finally:
            engine.clear()
        if engine.disabled:
            raise RuntimeError('worker cleanup failed')
        return rows, dict(uploads=engine.uploads, launches=engine.launches)


def oracle(batches, end, cancel):
    return [[native(data, keys, end, cancel) for data, keys in batch] for batch in batches]


def _matches(actual, expected):
    if type(expected) is int:
        return type(actual) is int and actual == expected
    return (type(actual) is list and len(actual) == len(expected)
            and all(_matches(a, b) for a, b in zip(actual, expected)))


def run(batches, *, factory, limits, sample, approved=False, cancel=None, deadline=None):
    end = prepare(batches, limits, approved, cancel)
    if deadline is not None:
        end = min(end, deadline)
    checkpoint(end, cancel)
    guard = Guard(limits, opted_in=True)
    with guard.session(sample(), monotonic(), limits.budget, lambda: None):
        def monitor():
            guard.check(sample(), monotonic())
        monitor()
        result = isolated(_worker, (factory, limits, batches, end), end,
                          limits.duration, cancel, monitor)
        monitor()
    expected = oracle(batches, end, cancel)
    block = _block_size(limits)
    launches = sum(len(range(0, len(data), block)) for batch in batches for data, _ in batch)
    if (type(result) is tuple and len(result) == 2 and _matches(result[0], expected)
            and type(result[1]) is dict and result[1].keys() == {'uploads', 'launches'}
            and all(type(n) is int for n in result[1].values())
            and result[1]['launches'] == launches
            and 1 <= result[1]['uploads'] <= launches):
        return result[0], 'verified', result[1]
    return expected, 'retry', {}
