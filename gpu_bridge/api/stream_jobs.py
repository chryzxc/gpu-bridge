"""Bounded reporting and one shared session budget for a streaming command."""
from time import monotonic

from gpu_bridge.routing.automatic import route
from gpu_bridge.routing.warm import Job, is_shortcut, native


class Jobs:
    def __init__(self, path):
        self.path = path
        self.remaining = 1.0
        self.failed = False
        self.fallback = False
        self.sent = 0
        self.total = 0
        self.rows = []

    def submit(self, job):
        row = dict(index=self.total, op=job.op, bytes=len(job.data), route='native')
        self.total += 1
        if not self.path:
            row['reason'] = 'local'
        elif len(job.data) < 65536 or is_shortcut(job):
            row['reason'] = 'small-or-shortcut'
        elif self.failed:
            row['reason'] = 'session-disabled'
        elif self.sent >= 4 or self.remaining <= 0:
            row['reason'] = 'budget'
        else:
            start = monotonic()
            report = route(((job,),), self.path, deadline=start + self.remaining)
            self.remaining -= monotonic() - start
            self.fallback |= report['fallback']
            if report['receipts']:
                self.sent += 1
                receipt = dict(report['receipts'][0], index=row['index'])
                row.update(route='session', receipt=receipt, reason=receipt['reason'])
            else:
                self.failed = True
                row['reason'] = 'session-unavailable'
            if len(self.rows) < 256:
                self.rows.append(row)
            return report['results'][0]
        if len(self.rows) < 256:
            self.rows.append(row)
        return native(job)

    def summary(self):
        transport = 'native' if not self.sent else ('session' if self.sent == self.total else 'mixed')
        return dict(route=transport, fallback=self.fallback, jobs=self.rows,
                    job_count=self.total, omitted_jobs=self.total - len(self.rows))


def logs(stream, patterns, path, *, runtime=None):
    keys = tuple(key.encode('utf-8') for key in patterns)
    if not 1 <= len(keys) <= 16 or any(not 1 <= len(k) <= 32 for k in keys):
        raise ValueError('invalid patterns')
    jobs = Jobs(path) if runtime is None else runtime
    overlap = max(map(len, keys)) - 1
    prefix = b''
    size = 0
    totals = [0] * len(keys)
    # Fit cold start, three warm samples and a direct turn within 1 MiB.
    chunk = (96 if runtime is not None else 256) * 1024
    while block := stream.read(chunk):
        size += len(block)
        data = prefix + block
        counts = jobs.submit(Job('search', data, keys=keys))
        # Matches entirely within the retained prefix were already counted.
        previous = native(Job('search', prefix, keys=keys)) if prefix else [0] * len(keys)
        for i, count in enumerate(counts):
            totals[i] += count - previous[i]
        prefix = data[-overlap:] if overlap else b''
    return dict(jobs.summary(), bytes=size, counts=totals)
