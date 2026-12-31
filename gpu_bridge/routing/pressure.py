"""Fresh host pressure for an explicitly selected, approved Linux lab GPU."""
from time import monotonic, sleep

from gpu_bridge.devices.telemetry import PCI, _counter, resolve
from gpu_bridge.sessions.shared_worker import GPU_TEMP_LIMIT


def ticks():
    with open('/proc/stat', encoding='ascii') as source:
        fields = source.readline(1024).split()
    if len(fields) < 9 or fields[0] != 'cpu':
        raise ValueError('cpu counters')
    values = list(map(int, fields[1:9]))
    if min(values) < 0:
        raise ValueError('cpu counters')
    total = sum(values)
    return total, total - values[3] - values[4]


def available():
    with open('/proc/meminfo', encoding='ascii') as source:
        mem = {line.split()[0]: int(line.split()[1]) for line in source
               if line.startswith(('MemTotal:', 'MemAvailable:'))}
    if not 0 <= mem['MemAvailable:'] <= mem['MemTotal:'] or mem['MemTotal:'] <= 0:
        raise ValueError('memory counters')
    return 100 * mem['MemAvailable:'] / mem['MemTotal:']


class LinuxPressure:
    def __init__(self, slot, opportunities=()):
        self.slot = slot
        self.opportunities = list(opportunities)
        self.previous = None
        try:
            self.previous = monotonic(), ticks()
        except (OSError, ValueError):
            pass

    def __call__(self):
        now = monotonic()
        if self.previous is None or now - self.previous[0] > .25:
            self.previous = now, ticks()
        at, (old, busy) = self.previous
        total, used = ticks()
        if total == old:
            sleep(.012)
            total, used = ticks()
        if total <= old or not 0 <= used - busy <= total - old:
            self.previous = None
            raise ValueError('cpu sample')
        if now - at >= .05:
            self.previous = now, (total, used)
        binding = resolve(self.slot)
        sample = binding.sample()
        if sample.device != self.slot or not 0 < sample.temp < GPU_TEMP_LIMIT:
            raise ValueError('device sample')
        return dict(at=at, cpu=100 * (used - busy) / (total - old), ram=available(),
                    gpu=_counter(PCI / self.slot / 'gpu_busy_percent'), free=sample.free,
                    opportunities=self.opportunities)
