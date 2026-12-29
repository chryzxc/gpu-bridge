"""Coarse behavioral buckets, not algorithm identifiers or offload decisions."""
import json
import os
import re
import stat
from pathlib import Path
from statistics import median


def track(frames, hz, totals):
    previous = {}
    for frame in frames:
        for key in previous.keys() & frame.keys():
            old, new = previous[key], frame[key]
            dt = new[0] - old[0]
            if dt <= 0 or any(b < a for a, b in zip(old[1:3], new[1:3])):
                continue
            user, system = new[1] - old[1], new[2] - old[2]
            faults = delay = 0
            if len(old) == len(new) == 5:
                faults = max(0, new[3] - old[3])
                delay = max(0, new[4] - old[4])
            cores = (user + system) / (hz * dt)
            row = totals.setdefault(key, dict(seconds=0., cpu=0., user_ticks=0, kernel_ticks=0,
                                              active=0, windows=0, faults=0, delay=0, multi=0))
            row['seconds'] += dt
            row['cpu'] += (user + system) / hz
            row['user_ticks'] += user
            row['kernel_ticks'] += system
            row['windows'] += 1
            row['active'] += int(cores >= .5)
            row['multi'] += int(cores >= 1.5)
            row['faults'] += int(faults >= 1000 * dt)
            row['delay'] += int(delay >= .25 * hz * dt)
        yield frame
        previous = frame


def opportunities(totals):
    buckets = {}
    for observed in totals.values():
        windows = observed['windows']
        signals = [name for name in ('active', 'faults', 'delay') if observed[name] * 2 >= windows]
        if not signals:
            continue
        kind = 'kernel-cpu' if observed['kernel_ticks'] >= observed['user_ticks'] else 'user-cpu'
        category = 'mixed' if len(signals) > 1 else {
            'active': kind, 'faults': 'page-faults', 'delay': 'block-delay'}[signals[0]]
        width = 'wide' if observed['multi'] * 2 >= windows else 'narrow'
        fingerprint = 'v1:' + category + ':' + width
        group = buckets.setdefault(fingerprint, dict(fingerprint=fingerprint, classification=category,
            processes=0, longest=0, cpu_seconds=0., process_seconds=0., eligibility='unknown'))
        group['processes'] += 1
        group['longest'] = max(group['longest'], windows)
        group['cpu_seconds'] += observed['cpu']
        group['process_seconds'] += observed['seconds']
    rows = list(buckets.values())
    for row in rows:
        row['mean_cores'] = round(row['cpu_seconds'] / row.pop('process_seconds'), 4)
        row['cpu_seconds'] = round(row['cpu_seconds'], 4)
    rank(rows, [])
    return rows


def rank(rows, history):
    for row in rows:
        name = row['fingerprint']
        prior = [run[name] for run in history if name in run]
        evidence = row['longest'] >= 3
        confidence = 'low' if not evidence else ('high' if len(prior) >= 3 else 'medium')
        row.update(prior_runs=len(prior), baseline_cores=median(prior) if prior else None,
                   confidence=confidence, priority=round(row['cpu_seconds'] *
                   (1 + len(prior) / 32) * (1 if evidence else .25), 4))
    rows.sort(key=lambda r: (-r['priority'], r['fingerprint']))


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate history key')
    return result


def load(directory):
    try:
        fd = os.open('history.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except FileNotFoundError:
        return []
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                or info.st_nlink != 1):
            raise ValueError('unsafe history')
        data = stream.read(32769)
    if len(data) > 32768:
        raise ValueError('oversized history')
    history = json.loads(data, object_pairs_hook=_unique_keys)
    if not isinstance(history, list) or len(history) > 32:
        raise ValueError('invalid history')
    for run in history:
        if not isinstance(run, dict):
            raise ValueError('invalid run')
        for name, value in run.items():
            if (not re.fullmatch(r'v1:(user-cpu|kernel-cpu|mixed|page-faults|block-delay):(wide|narrow)', name)
                    or type(value) not in (float, int) or not 0 <= value <= 1048576):
                raise ValueError('invalid profile')
    return history


def learn(report, directory=None):
    import fcntl
    directory = directory if directory is not None else Path.home() / '.gpu-bridge-patterns'
    directory.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('unsafe directory')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = load(fd)
        rows = report['opportunities']
        rank(rows, history)
        history.append({r['fingerprint']: r['mean_cores'] for r in rows if r['longest'] >= 3})
        temp = 'pending-' + os.urandom(12).hex()
        out = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd)
        try:
            with os.fdopen(out, 'w', encoding='ascii') as stream:
                json.dump(history[-32:], stream, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, 'history.json', src_dir_fd=fd, dst_dir_fd=fd)
        except BaseException:
            os.unlink(temp, dir_fd=fd)
            raise
    finally:
        os.close(fd)
