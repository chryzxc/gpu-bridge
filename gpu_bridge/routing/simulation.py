"""Single-worker policy model only. No driver access, threads or real jobs."""
from math import isfinite


def _number(x):
    return type(x) is int or (type(x) is float and isfinite(x))


class Simulator:
    def __init__(self, clock):
        self.clock = clock
        self.reserved = 0
        self.active = None
        self.quarantined = False
        self.serial = 0

    def begin(self, state, size, deadline):
        now = self.clock()
        if not (_number(deadline) and _number(now) and now < deadline):
            return 'stop', 'deadline'
        if self.quarantined or self.active is not None:
            return 'cpu', 'unavailable'
        if type(state) is not dict or state.get('known') is not True:
            return 'cpu', 'unknown'
        age, temp, limit = (state.get(k) for k in ('age', 'temperature', 'limit'))
        if not (all(map(_number, (age, temp, limit))) and 0 <= age <= 2 and 0 <= temp < limit):
            return 'cpu', 'telemetry'
        free = state.get('free')
        if type(free) is not int or type(size) is not int or not 0 < size <= min(free, 16 << 20):
            return 'cpu', 'capacity'
        self.serial += 1
        self.active = self.serial
        self.reserved = size
        self.deadline = deadline
        return 'simulate', self.active

    def finish(self, ticket, outcome):
        """Consume a ticket once. Only valid, timely completions can be accepted."""
        if type(ticket) is not int or ticket != self.active:
            return 'discard'
        self.active = None
        self.reserved = 0
        now = self.clock()
        if not _number(now) or now >= self.deadline:
            self.quarantined = True
            return 'stop'
        if outcome == 'cancel':
            return 'discard'
        if outcome == 'ok':
            return 'accept'
        self.quarantined = True
        return 'retry_cpu' if outcome in ('lost', 'mismatch') else 'stop'
