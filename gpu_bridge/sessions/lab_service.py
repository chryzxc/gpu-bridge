"""Explicit, socket-activated disposable-lab worker; not a service template."""
import argparse
import sys

from gpu_bridge.sessions.service import activated
from gpu_bridge.sessions.shared import Session


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--approved-lab', action='store_true', required=True)
    parser.add_argument('--backend', choices=('gpu', 'pocl'), required=True)
    parser.add_argument('--device')
    args = parser.parse_args()
    if (args.backend == 'gpu') != (args.device is not None):
        parser.error('GPU requires an exact device; PoCL accepts no device')
    if args.backend == 'gpu':
        from gpu_bridge.routing.pressure import LinuxPressure
        from gpu_bridge.devices.telemetry import _slot
        try:
            _slot(args.device)
        except (TypeError, ValueError):
            parser.error('invalid device')
        observe = lambda: LinuxPressure(args.device)
    else:
        observe = lambda: None

    def create():
        return Session(args.backend, approved=True, device=args.device,
                       seconds=4 if args.backend == 'gpu' else 60,
                       observe=observe(), verified_result=True, min_candidate_bytes=65536)

    return activated(create, cancel_fd=4)


if __name__ == '__main__':
    sys.exit(main())
