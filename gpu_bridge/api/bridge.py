"""Single-owner application search. Native by default; isolated PoCL CPU lab only."""
from collections import OrderedDict
from math import ceil
from statistics import median
from time import monotonic

from gpu_bridge.compute.candidate import Profile, execute, prefer_device, validate, workload_id


def _pair(data, keys, reverse, cancel):
    elapsed = {}
    results = {}
    for trial in ((True, False) if reverse else (False, True)):
        start = monotonic()
        # First-use CPU OpenCL compilation can exceed the normal search limit.
        counts, route = execute(data, keys, trial_mode=trial, cancel=cancel,
                                worker_limit=20, timeout=25)
        elapsed[trial] = (monotonic() - start) * 1000
        if route != ('verified' if trial else 'native'):
            raise RuntimeError('unverified calibration')
        results[trial] = counts
    if results[True] != results[False]:
        raise RuntimeError('calibration mismatch')
    return elapsed[False], elapsed[True]


class Bridge:
    """Bounded host originals plus a single short-lived workload history."""
    def __init__(self, mode='auto', *, budget=16 << 20, cpu_lab=False):
        if mode not in ('auto', 'native') or type(budget) is not int or not 0 < budget <= 16 << 20:
            raise ValueError('invalid mode or byte budget')
        self._lab = cpu_lab is True and mode == 'auto'
        self._budget = budget
        self._data = OrderedDict()
        self._used = 0
        self._history = []
        self.route = None

    def cache(self, key, data):
        if (type(key) is not str or not 0 < len(key) <= 128
                or type(data) is not bytes or not 0 < len(data) <= self._budget):
            raise ValueError('expected a short name and nonempty immutable bytes within budget')
        self._used -= len(self._data.pop(key, b''))
        while self._used + len(data) > self._budget or len(self._data) >= 1024:
            self._used -= len(self._data.popitem(last=False)[1])
        self._used += len(data)
        self._data[key] = data
        self._history.clear()

    def calibrate(self, key, patterns, *, pairs=30, cancel=None):
        if not self._lab:
            raise PermissionError('explicit isolated CPU lab only')
        if type(pairs) is not int or not 1 <= pairs <= 60:
            raise ValueError('expected 1-60 pairs')
        data = self._data[key]
        validate(data, patterns)
        identity = workload_id(data, patterns)
        previous, self._history = self._history, []
        rows = [_pair(data, patterns, i % 2, cancel) for i in range(pairs)]
        cpu, trial = zip(*rows)
        index = ceil(.95 * pairs) - 1
        profile = Profile(median(cpu), median(trial), sorted(cpu)[index], sorted(trial)[index],
                          pairs, identity, 'pocl-cpu-v1', monotonic())
        if pairs >= 30 and prefer_device(profile, 0, 0):
            valid = [p for p in previous if p.workload == identity
                     and 0 <= profile.measured - p.measured <= 60]
            self._history = valid[-2:] + [profile]
        return profile

    def search(self, key, patterns, *, psi=None, age=None, cancel=None):
        data = self._data[key]
        self._data.move_to_end(key)
        self.route = None
        profile = None
        if self._lab and len(self._history) == 3:
            if 0 <= monotonic() - self._history[0].measured <= 60:
                profile = self._history[-1]
            else:
                self._history.clear()
        try:
            counts, self.route = execute(data, patterns, profile=profile, psi=psi,
                                         age=age, cancel=cancel)
        finally:
            if self.route in (None, 'retry'):
                self._history.clear()
        return counts
