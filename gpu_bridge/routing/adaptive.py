"""Single-owner, bounded lab routing. Never promotes the shared CPU service."""
import builtins
import json
from collections import Counter, deque
from contextlib import contextmanager
from threading import get_ident
from time import monotonic, perf_counter_ns, time_ns

from gpu_bridge.devices.telemetry import _slot
from gpu_bridge.routing.warm import Job, OPS, exact, is_shortcut, native, qualify
from gpu_bridge.sessions.shared_protocol import MAX_SECONDS, _valid_result
from gpu_bridge.sessions.shared_worker import Worker, child


def admission(observe, size):
    """An observation may veto a dispatch but cannot grant device access."""
    try:
        s = observe()
        if type(s['at']) not in (float, int) or not 0 <= monotonic() - s['at'] <= .5:
            return 'unobserved'
        if any(type(s[k]) not in (float, int) or not 0 <= s[k] <= 100
               for k in ('cpu', 'ram', 'gpu')) or type(s['free']) is not int:
            return 'unobserved'
        if s['ram'] < 20 or s['gpu'] >= 80 or s['free'] < (2 << 30) + size:
            return 'pressure'
        patterns = s['opportunities']
        if type(patterns) is not list or len(patterns) > 64:
            return 'unobserved'
        if s['cpu'] < 50 and not any(
                p['classification'] == 'user-cpu' and p['confidence'] == 'high'
                and type(p['prior_runs']) is int and p['prior_runs'] >= 3 for p in patterns):
            return 'idle'
    except Exception:
        return 'unobserved'
    return None


class Adaptive:
    def __init__(self, *, backend='native', approved=False, device=None,
                 promote=False, events=None, observe=None):
        self.observe = observe
        if backend not in MAX_SECONDS or type(promote) is not bool:
            raise ValueError('invalid policy')
        if backend != 'native' and approved is not True:
            raise PermissionError('isolated lab required')
        if backend == 'gpu':
            if type(device) is not str:
                raise ValueError('exact device required')
            _slot(device)
            if observe is None:
                from gpu_bridge.routing.pressure import LinuxPressure
                self.observe = LinuxPressure(device)
        elif device is not None or (backend == 'native' and promote):
            raise ValueError('unexpected device or promotion')
        self.backend, self.promote = backend, promote
        self.worker = Worker(backend, device, monotonic() + MAX_SECONDS[backend], child, 8)
        self.started = self.disabled = self.closed = False
        self.events = events
        self.sequence = self.dropped = 0
        self.buckets = {}
        self.owner = get_ident()
        self.routes = Counter()

    def summary(self):
        return dict(routes=dict(self.routes), job_count=self.sequence, dropped_events=self.dropped)

    def submit(self, job):
        return self.apply(job)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @contextmanager
    def capture(self, namespace):
        """Intercept ordinary sum(bytes) only in a consenting module."""
        if type(namespace) is not dict or 'sum' in namespace or namespace is vars(builtins):
            raise ValueError('requires a module namespace without a sum override')
        owner = get_ident()
        original = builtins.sum
        active = True

        def automatic(iterable, /, start=0):
            if (active and not self.closed and get_ident() == owner and type(iterable) is bytes
                    and 0 < len(iterable) <= 1 << 20 and type(start) is int):
                return start + self.apply(Job('sum', iterable))
            return original(iterable, start)

        namespace['sum'] = automatic
        try:
            yield
        finally:
            active = False
            if namespace.get('sum') is automatic:
                del namespace['sum']

    def close(self):
        if not self.closed:
            self.closed = True
            self.worker.cancel()
            self.worker.close()

    @staticmethod
    def _reference(job):
        start = perf_counter_ns()
        result = native(job)
        return result, perf_counter_ns() - start

    def apply(self, job):
        if self.closed or self.owner != get_ident():
            raise RuntimeError('closed or wrong thread')
        if type(job) is not Job:
            raise TypeError('expected Job')
        start = perf_counter_ns()
        self.sequence += 1
        row = dict(event='operation', sequence=self.sequence, backend=self.backend,
                   op=job.op, bytes=len(job.data), route='cpu', checked=False,
                   cpu_ns=None, dispatch_ns=None, cpu_saved_ns=None)
        try:
            return self._apply(job, row)
        except Exception:
            row.update(route='error', reason='failed')
            raise
        finally:
            self.routes[row['route']] += 1
            row.update(at_ns=time_ns(), total_ns=perf_counter_ns() - start,
                       dropped_before=self.dropped)
            if self.events is not None:
                try:
                    print(json.dumps(row), file=self.events, flush=True)
                except Exception:  # A failed observer must not change an answer.
                    self.dropped += 1

    def _apply(self, job, row):
        if job.op not in OPS:
            reason = 'unsupported'
        elif len(job.data) < 65536:
            reason = 'small'
        elif is_shortcut(job):
            reason = 'shortcut'
        elif self.backend == 'native':
            reason = 'candidate'
        elif self.disabled:
            reason = 'disabled'
        elif monotonic() >= self.worker.end:
            reason = 'expired'
        elif self.worker.budget and not self.worker.budget.fits(job.device_bytes):
            reason = 'budget'
        else:
            reason = admission(self.observe, job.device_bytes) if self.observe is not None else None
            if reason is None:
                return self._candidate(job, row)
        row['reason'] = reason
        result, row['cpu_ns'] = self._reference(job)
        return result

    def _candidate(self, job, row):
        key = job.op, len(job.data), job.dims, tuple(map(len, job.keys))
        if key not in self.buckets:
            if len(self.buckets) >= 256:
                self.buckets.pop(next(iter(self.buckets)))
            self.buckets[key] = deque(maxlen=5), 0
        samples, streak = self.buckets[key]
        ready = qualify(samples)
        direct = self.promote and ready and streak < 3
        if not direct:
            reference, cpu = self._reference(job)
            row['cpu_ns'] = cpu
            if cpu <= 0 or any(not 0 < d * 5 < min(c, cpu) * 4 for c, d in samples):
                row['reason'] = 'not-faster'
                samples.clear()
                samples.append((0, 0))  # Quarantine this shape until eviction.
                return reference
        cold = not self.started
        start = perf_counter_ns()
        try:
            if cold:
                self.worker.start()
                self.started = True
            if cold and self.backend == 'gpu':
                veto = admission(self.observe, job.device_bytes)
                if veto is not None:
                    row.update(reason=veto, cold=True, startup_ns=perf_counter_ns() - start)
                    if direct:
                        reference, row['cpu_ns'] = self._reference(job)
                    return reference
            values = self.worker.run([job])
            if type(values) is not list or len(values) != 1:
                raise ValueError('invalid batch')
            value = values[0]
            if job.op == 'resize':
                valid = type(value) is bytes and len(value) == 4 * job.dims[2] * job.dims[3]
            else:
                valid = _valid_result(job, value)
            if not valid or (not direct and not exact(reference, value)):
                raise ValueError('invalid result')
            self.worker.check()
        except Exception:
            self.disabled = True
            row.update(reason='fallback', dispatch_ns=perf_counter_ns() - start)
            self.worker.cancel()
            if direct:
                reference, row['cpu_ns'] = self._reference(job)
            return reference
        elapsed = perf_counter_ns() - start
        row.update(dispatch_ns=elapsed, cold=cold)
        if direct:
            row.update(reason='qualified', route=self.backend)
            if not 0 < elapsed * 5 < min(c for c, _ in samples) * 4:
                samples.clear()
                samples.append((0, 0))
                row['demoted'] = True
            self.buckets[key] = samples, streak + 1
            return value
        if not cold:
            samples.append((cpu, elapsed))
        self.buckets[key] = samples, 0
        row.update(reason='recheck' if ready else 'calibration', checked=True,
                   paired_delta_ns=cpu - elapsed)
        return reference
