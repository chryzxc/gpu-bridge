"""Opt-in Linux CPU discovery. Never decides whether a GPU can run code."""
import os
from itertools import islice
from time import monotonic, sleep


def snapshot():
    rows = {}
    uid, observer = os.getuid(), os.getpid()
    with os.scandir('/proc') as entries:
        processes = (e for e in entries if e.name.isdecimal())
        for entry in islice(processes, 4096):
            try:
                pid = int(entry.name)
                if pid == observer:
                    continue
                # Pin the PID directory so reuse cannot redirect the checked read.
                pid_fd = os.open(entry.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    if os.fstat(pid_fd).st_uid != uid:
                        continue
                    with open('stat', 'rb', opener=lambda path, flags: os.open(
                            path, flags | os.O_NOFOLLOW, dir_fd=pid_fd)) as stat:
                        raw = stat.read()
                finally:
                    os.close(pid_fd)
                now = monotonic()
                fields = raw.rsplit(b')', 1)[1].split()
                # Fields begin at state (3); discard the entire command name.
                counters = (now, int(fields[11]), int(fields[12]))
                if len(fields) > 39:
                    # minflt + majflt and delayacct_blkio_ticks; no argument or file data.
                    counters += (int(fields[7]) + int(fields[9]), int(fields[39]))
                rows[pid, int(fields[19])] = counters
            except (OSError, ValueError, IndexError):
                continue
        truncated = next(processes, None) is not None
    return rows, truncated


def summarize(frames, hz):
    previous = {}
    history = {}
    from gpu_bridge.api import patterns
    totals = {}
    for current in patterns.track(frames, hz, totals):
        for key in previous.keys() & current.keys():
            then, old_user, old_system = previous[key][:3]
            now, user, system = current[key][:3]
            if now <= then or user < old_user or system < old_system:
                continue
            delta = user - old_user + system - old_system
            cores = delta / ((now - then) * hz)
            if cores < 0.5:
                continue
            row = history.setdefault(key, dict(hot_windows=0, multi=0, ticks=0, kernel=0))
            row['hot_windows'] += 1
            row['multi'] += int(cores >= 1.5)
            row['ticks'] += delta
            row['kernel'] += system - old_system
        previous = current

    profiles: list[dict] = []
    for row in history.values():
        if row['hot_windows'] < 3:
            pattern = 'intermittent'
        elif row['kernel'] * 2 >= row['ticks']:
            pattern = 'kernel-heavy'
        elif row['multi'] >= 3:
            pattern = 'recurring-multicore'
        else:
            pattern = 'repeated-cpu'
        profiles.append(dict(pattern=pattern, hot_windows=row['hot_windows'],
                             multicore_windows=row['multi'], hot_cpu_seconds=round(row['ticks'] / hz, 3),
                             eligibility='unknown', next_step={
                                 'kernel-heavy': 'inspect-system-cost',
                                 'intermittent': 'collect-more-evidence',
                                 'recurring-multicore': 'profile-parallel-regions',
                                 'repeated-cpu': 'profile-hot-functions',
                             }[pattern]))
    profiles.sort(key=lambda p: (-p['hot_cpu_seconds'], -p['hot_windows'], p['pattern'],
                                 -p['multicore_windows']))
    return dict(profiles=profiles[:20], omitted=len(profiles[20:]), offload_enabled=False,
                opportunities=patterns.opportunities(totals))


def observe(samples, *, learn=False):
    if not 3 <= samples <= 60:
        raise ValueError('expected 3-60 observation intervals')
    limited = False

    def frames():
        nonlocal limited
        for index in range(samples + 1):
            if index:
                sleep(1)
            counters, capped = snapshot()
            limited |= capped
            yield counters

    result = summarize(frames(), os.sysconf('SC_CLK_TCK'))
    result.update(intervals=samples, scan_limit_hit=limited, learning='disabled')
    if learn and limited:
        result['learning'] = 'skipped-truncated'
    elif learn:
        from gpu_bridge.api import patterns
        patterns.learn(result)
        result['learning'] = 'updated'
    return result
