"""Route bounded jobs to an explicitly inherited, trusted Linux session."""
import os
import stat
from pathlib import Path
from time import monotonic

from gpu_bridge.routing.warm import OPS, is_shortcut, native_group
from gpu_bridge.sessions.shared import exchange


def trusted(path):
    try:
        target = Path(path)
        if not target.is_absolute() or target.name != 'queue':
            return False
        folder = target.parent.lstat()
        peer = target.lstat()
        return (stat.S_ISDIR(folder.st_mode) and not folder.st_mode & 0o077
                and stat.S_ISSOCK(peer.st_mode)
                and folder.st_uid == peer.st_uid == os.geteuid())
    except (OSError, ValueError, TypeError):
        return False


def route(groups, path, *, deadline=None):
    enabled = trusted(path)
    failed = not enabled
    limit = monotonic() + 1.0
    deadline = limit if deadline is None else min(deadline, limit)
    results = []
    receipts = []
    for group in groups:
        local = []
        for job in group:
            index = len(results)
            results.append(None)
            if (enabled and len(receipts) < 4 and job.op in OPS
                    and len(job.data) >= 65536 and not is_shortcut(job)):
                request = dict(op=job.op, data=job.data.hex(), other=job.other.hex(),
                               keys=[k.hex() for k in job.keys], dims=list(job.dims),
                               source='auto', receipt=True)
                try:
                    reply = exchange(path, request, deadline=deadline)
                    if 'error' in reply:
                        raise ValueError('session declined')
                    results[index] = ({'hex': reply['hex']} if 'hex' in reply
                                      else reply['result'])
                    receipts.append(dict(index=index, **reply['receipt']))
                    continue
                except (OSError, ValueError, TypeError, KeyError, RecursionError):
                    enabled = False
                    failed = True
            local.append((index, job))
        if local:
            values = native_group(tuple(job for _, job in local))
            for (index, _), value in zip(local, values, strict=True):
                results[index] = {'hex': value.hex()} if type(value) is bytes else value
    transport = 'native' if not receipts else ('session' if len(receipts) == len(results) else 'mixed')
    return dict(requested='auto', route=transport, results=results,
                fallback=failed or any(r['reason'] == 'fallback' for r in receipts),
                receipts=receipts)
