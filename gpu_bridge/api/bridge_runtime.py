"""Application-owned CPU worker. No listener, persistence or GPU dispatch."""
import json
from time import monotonic, process_time

from gpu_bridge.api.bridge import Bridge
from gpu_bridge.compute.candidate import peak_rss_kib, validate
from gpu_bridge.routing.warm_io import decode_request

LIMIT = 65536


def _prepare(jobs):
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= 16:
        raise ValueError('invalid batch')
    groups = {}
    size = 0
    for index, job in enumerate(jobs):
        if not isinstance(job, (list, tuple)) or len(job) != 2:
            raise ValueError('invalid job')
        text, keys = job
        if (not isinstance(text, str) or not text or not isinstance(keys, list)
                or not all(isinstance(k, str) for k in keys)):
            raise ValueError('invalid input')
        data, patterns = text.encode(), tuple(k.encode() for k in keys)
        validate(data, patterns)
        size += len(data) + sum(map(len, patterns))
        if size > LIMIT:
            raise ValueError('batch too large')
        groups.setdefault((data, patterns), []).append(index)
    return groups


class Scheduler:
    def __init__(self):
        self.bridge = Bridge(mode='native', budget=LIMIT)
        self.native = self.reused = self.rejected = self.failed = 0
        self.last_ms = None

    def batch(self, jobs):
        groups = _prepare(jobs)
        results = [None] * len(jobs)
        start = monotonic()
        try:
            # Approximate work by bytes scanned across all patterns. Stable ties.
            for data, patterns in sorted(groups, key=lambda job: len(job[0]) * len(job[1])):
                self.bridge.cache('current', data)
                counts = self.bridge.search('current', patterns)
                self.native += 1
                positions = groups[data, patterns]
                self.reused += len(positions) - 1
                for index in positions:
                    results[index] = counts.copy()
            return results
        finally:
            self.last_ms = round((monotonic() - start) * 1000, 3)
            # Release the host store between requests, even on failure.
            self.bridge = Bridge(mode='native', budget=LIMIT)

    def stats(self):
        return dict(native=self.native, reused=self.reused, rejected=self.rejected,
                    failed=self.failed, gpu_jobs=0, last_ms=self.last_ms,
                    peak_ram_kib=peak_rss_kib(), cpu_seconds=round(process_time(), 4))


def dashboard(scheduler, *, approved=False):
    stats = scheduler.stats()
    vram = 'unavailable'
    if approved is True:
        from gpu_bridge.devices.probe import snapshot
        try:
            reading = snapshot()
            vram = f"{reading['free_mib']:.1f} / {reading['total_mib']:.1f} MiB free"
        except Exception:
            vram = 'unavailable (probe failed)'
    latency = 'n/a' if stats['last_ms'] is None else f"{stats['last_ms']:.3f} ms"
    ram = stats['peak_ram_kib']
    memory = 'unavailable' if ram is None else f'{ram / 1024:.1f} MiB'
    return (f"GPU Bridge | CPU {stats['cpu_seconds']:.4f} s | Peak RAM {memory}\n"
            f"GPU disabled | VRAM {vram} | GPU jobs: 0\n"
            f"Native jobs: {scheduler.native} | Reused: {scheduler.reused} | Last batch: {latency}\n"
            f"Rejected: {scheduler.rejected} | Failed: {scheduler.failed}")


def serve(source, output):
    scheduler = Scheduler()
    while line := source.readline(LIMIT + 1):
        if len(line) > LIMIT:
            print(json.dumps({'error': 'request too large'}), file=output, flush=True)
            return 2
        try:
            request = decode_request(line)
            if len(request) != 1:
                raise ValueError('invalid request')
            if request.get('stats') is True:
                reply = scheduler.stats()
            elif request.get('dashboard') is True:
                reply = {'dashboard': dashboard(scheduler)}
            elif 'jobs' in request:
                reply = {'counts': scheduler.batch(request['jobs'])}
            else:
                raise ValueError('unknown operation')
        except (ValueError, RecursionError):
            scheduler.rejected += 1
            reply = {'error': 'invalid request'}
        except (TimeoutError, RuntimeError):
            scheduler.failed += 1
            reply = {'error': 'search failed'}
        print(json.dumps(reply), file=output, flush=True)
    return 0
