"""Single-use lab policy. No device discovery, driver calls or background polling."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Limits:
    device: str
    ceiling: float
    max_age: float
    budget: int
    reserve: int
    duration: float


@dataclass(frozen=True)
class Sample:
    device: str
    at: float
    temp: float
    free: int


def _valid(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def within_lab_limits(p):
    """Common bounds for the Linux adapters, not approval or a device binding."""
    return (type(p) is Limits and type(p.device) is str and bool(p.device.strip())
            and type(p.budget) is int and 32768 <= p.budget <= 16 << 20
            and type(p.reserve) is int and p.reserve >= 2 << 30
            and _valid(p.ceiling) and 0 < p.ceiling <= 65
            and _valid(p.max_age) and 0 < p.max_age <= .5
            and _valid(p.duration) and 0 < p.duration <= 5)


class Guard:
    """Caller supplies monotonic seconds, degrees Celsius and byte counts."""
    def __init__(self, limits, *, opted_in=False):
        self._policy = limits
        self._state = 'new' if opted_in is True else 'closed'

    def _require(self, condition):
        if not condition:
            self._state = 'closed'
            raise PermissionError('lab policy declined or stopped this session')

    def _validate(self, sample, now, extra):
        p = self._policy
        self._require(type(sample) is Sample and type(sample.device) is str
                      and sample.device == p.device and _valid(now) and now >= 0
                      and _valid(sample.at) and 0 <= sample.at <= now
                      and now - sample.at <= p.max_age and _valid(sample.temp)
                      and 0 <= sample.temp < p.ceiling and type(sample.free) is int
                      and sample.free >= p.reserve + extra)

    def start(self, sample, now, size):
        p = self._policy
        self._require(self._state == 'new' and type(p) is Limits
                      and type(p.device) is str and bool(p.device.strip())
                      and all(_valid(x) and x > 0 for x in (p.ceiling, p.max_age, p.duration))
                      and type(p.reserve) is int and p.reserve > 0
                      and type(p.budget) is int and type(size) is int
                      and 0 < size <= p.budget <= 16 << 20)
        self._validate(sample, now, size)
        self._size = size
        self._prelaunch = False
        self._state = 'running'
        self._start = self._last = now
        self._sample_at = sample.at

    def check(self, sample, now, *, before_start=False):
        self._require(self._state == 'running')
        # Only a running child may already have allocated its buffers.
        self._validate(sample, now, self._size if before_start else 0)
        self._require(now >= self._last and sample.at >= self._sample_at
                      and now - self._last <= self._policy.max_age
                      and now - self._start < self._policy.duration)
        self._last, self._sample_at = now, sample.at
        self._prelaunch = before_start is True

    def permits_launch(self, now):
        """Check the snapshot copied at spawn, not a subsequent parent heartbeat."""
        return (self._state == 'running' and self._prelaunch
                and _valid(now) and now >= self._last
                and now - self._sample_at <= self._policy.max_age
                and now - self._start < self._policy.duration)

    @contextmanager
    def session(self, sample, now, size, cleanup):
        self._require(callable(cleanup))
        self.start(sample, now, size)
        try:
            yield self
        finally:
            self._state = 'closed'
            cleanup()
