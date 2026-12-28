"""Read a single device's memory counters in an approved isolated lab."""
import argparse
import json

from gpu_bridge.devices.telemetry import PCI, discover

MIB = 1 << 20


APPROVED_DEVICES = frozenset()


def allowed(name, free_mib):
    return name in APPROVED_DEVICES and free_mib is not None and free_mib >= 512


def verify(expected, actual):
    if expected != actual:
        raise ValueError('result mismatch; discard GPU data')


def snapshot(root=PCI):
    reading = discover(root).snapshot()
    return {'total_mib': reading.total / MIB, 'free_mib': reading.free / MIB}


def exercise():
    raise RuntimeError('GPU execution disabled: use only a supervised lab trial')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exercise', action='store_true', help='retired; refuses unsupervised GPU work')
    print(json.dumps(exercise() if parser.parse_args().exercise else snapshot(), indent=2))
