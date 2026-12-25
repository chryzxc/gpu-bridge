"""Linux observations and single-request adapters. No implicit hardware access."""
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import median
from time import monotonic, sleep

from candidate import native, number, validate, workload_id
from lab_guard import Limits


def snapshot():
    rows = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            raw = path.read_bytes().decode(errors='replace')
            prefix, fields = raw.rsplit(')', 1)
            name = re.sub(r'[^a-zA-Z0-9_.+-]', '_', prefix.split('(', 1)[1])[:32]
            parts = fields.split()
            rows[int(path.parent.name), int(parts[19])] = name, int(parts[11]) + int(parts[12])
        except (OSError, ValueError, IndexError):
            continue  # Vanished or inaccessible process.
    return rows


def rank(before, after, elapsed, hz):
    ticks = Counter()
    for identity, (name, total) in after.items():
        prior = before.get(identity)
        if prior and prior[0] == name and total > prior[1]:
            ticks[name] += total - prior[1]
    return [dict(name=name, core_pct=round(100 * delta / (elapsed * hz), 2),
                 eligibility='unknown') for name, delta in ticks.most_common(10)]


def hotspots(samples):
    hz = os.sysconf('SC_CLK_TCK')
    before, start = snapshot(), monotonic()
    for _ in range(samples):
        sleep(1)
        after, end = snapshot(), monotonic()
        yield dict(top=rank(before, after, end - start, hz), visible=len(after))
        before, start = after, end


@dataclass(frozen=True)
class Session:
    case: tuple
    name: str
    pairs: tuple  # Independently reviewed, exact, end-to-end (CPU ms, trial ms).


def case_id(data, keys, limits, runtime):
    return 'overlap-v1', workload_id(data, keys), limits, runtime


def baseline(case, sessions):
    if type(sessions) not in (list, tuple) or len(sessions) != 3:
        return None
    names, medians = set(), []
    for row in sessions:
        if (type(row) is not Session or row.case != case or type(row.name) is not str
                or not row.name.strip() or row.name.strip() in names
                or type(row.pairs) is not tuple or not 30 <= len(row.pairs) <= 10000):
            return None
        names.add(row.name.strip())
        if any(type(p) is not tuple or len(p) != 2 or
               not all(number(x) and x > 0 for x in p) for p in row.pairs):
            return None
        cpu, trial = zip(*row.pairs)
        index = ceil(.95 * len(cpu)) - 1
        if (median(trial) > .85 * median(cpu)
                or sorted(trial)[index] > 1.05 * sorted(cpu)[index]):
            return None
        medians.append(median(cpu))
    return median(medians)


def safe(p):
    return (type(p) is Limits and type(p.device) is str and bool(p.device)
            and type(p.budget) is int and 32768 <= p.budget <= 16 << 20
            and type(p.reserve) is int and p.reserve >= 2 << 30
            and number(p.ceiling) and 0 < p.ceiling <= 65
            and number(p.max_age) and 0 < p.max_age <= .5
            and number(p.duration) and 0 < p.duration <= 3.8)


def route(data, keys, *, approved=False, limits=None, runtime=None, sessions=(), cancel=None):
    """One bounded search. Only the trusted isolated supervisor supplies policy."""
    start = monotonic()
    end = start + 4.5
    validate(data, keys)
    if not 0 < len(data) <= 1 << 20:
        raise ValueError('invalid corpus length')
    reference = None
    if approved is True and safe(limits) and type(runtime) is str and runtime.strip():
        reference = baseline(case_id(data, keys, limits, runtime), sessions)
    counts, status, reason = None, 'native', 'not-qualified'
    if reference is not None and monotonic() + limits.duration < end:
        try:
            from lab_linux import run
            counts, outcome = run(data, keys, limits=limits, approved=True, cancel=cancel)
            if outcome == 'verified':
                status, reason = 'verified', 'qualified'
            elif outcome in ('native', 'retry'):
                reason = 'no-monitor' if outcome == 'native' else 'trial-failed'
            else:
                counts, reason = None, 'unknown-outcome'
        except InterruptedError:
            raise
        except TimeoutError:
            reason = 'timeout'
        except (OSError, RuntimeError, ValueError, ImportError, MemoryError):
            reason = 'trial-unavailable'
    if counts is None:
        counts = native(data, keys, end, cancel)
    if cancel is not None and cancel.is_set():
        raise InterruptedError('cancelled')
    now = monotonic()
    if now >= end:
        raise TimeoutError('search deadline reached')
    seconds = now - start
    return dict(counts=counts, status=status, reason=reason, seconds=seconds,
                saved_ms=reference - seconds * 1000 if status == 'verified' else None)


def one(source, **policy):
    raw = source.readline(65537)
    if len(raw) > 65536:
        raise ValueError('oversized input')
    job = json.loads(raw.decode('utf-8'))
    if (type(job) is not dict or set(job) != {'text', 'patterns'} or
            type(job['text']) is not str or type(job['patterns']) is not list or
            not all(type(p) is str for p in job['patterns'])):
        raise ValueError('invalid search')
    return route(job['text'].encode(), tuple(p.encode() for p in job['patterns']), **policy)
