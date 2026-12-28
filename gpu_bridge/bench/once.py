"""Single synthetic search. Physical trials require an external supervisor."""
import argparse
import json
import sys
from time import monotonic

from gpu_bridge.compute.candidate import execute
from gpu_bridge.devices.lab_guard import Limits

LOG = b'INFO ok\nWARN retry\nERROR retry\n' * 128
KEYS = (b'ERROR', b'retry', b'timeout')
EXPECTED = {(LOG, KEYS): [128, 256, 0], (b'ababa', (b'aba',)): [2],
            (b'ababa', (b'aba', b'ba')): [2, 2]}


def check(data, keys, *, slot=None, approved=False):
    expected = EXPECTED.get((data, keys))
    if expected is None:
        raise ValueError('fixed fixtures only')
    start = monotonic()
    if slot is None and approved is False:
        backend = 'pocl-cpu'
        counts, status = execute(data, keys, trial_mode=True)
    elif slot is not None and approved is True:
        from gpu_bridge.devices.lab_linux import run
        backend = 'physical-gpu'
        limits = Limits(slot, 65, .5, 32768, 2 << 30, 3.8)
        counts, status = run(data, keys, limits=limits, approved=True)
    else:
        raise PermissionError('device and approval must be paired')
    if status != 'verified' or counts != expected:
        raise RuntimeError('trial not verified')
    return dict(backend=backend, status=status, counts=counts, seconds=monotonic() - start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--approved-lab', action='store_true')
    parser.add_argument('--device')
    args = parser.parse_args()
    if args.approved_lab != (args.device is not None):
        parser.error('device and approval must be paired')
    data = sys.stdin.buffer.read(len(LOG) + 1)
    if data != LOG:
        parser.error('expected exact once.cjs fixture')
    print(json.dumps(check(data, KEYS, slot=args.device, approved=args.approved_lab)))
