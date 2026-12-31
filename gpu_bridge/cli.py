"""CPU-first application tools. Physical execution requires an approved disposable lab."""
import argparse
import json
from statistics import median
from time import perf_counter_ns

from gpu_bridge.api.bridge import Bridge


def benchmark(bridge):
    repeats = 4096
    bridge.cache('sample', b'ababa|' * repeats)
    times = []
    for _ in range(5):
        start = perf_counter_ns()
        counts = bridge.search('sample', (b'aba', b'ba'))
        times.append(perf_counter_ns() - start)
        if counts != [2 * repeats, 2 * repeats]:
            raise RuntimeError('unexpected search result')
    return dict(route=bridge.route, samples=len(times), median_ms=median(times) / 1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status', help='show the CLI policy without probing devices')
    commands.add_parser('benchmark', help='time five synthetic CPU searches')
    search = commands.add_parser('search', help='count overlapping UTF-8 matches')
    search.add_argument('text')
    search.add_argument('patterns', nargs='+', help='1-16 patterns, each 1-32 bytes')
    detect = commands.add_parser('detect', allow_abbrev=False, help='count visible PCI-addressable GPUs')
    detect.add_argument('--approved-lab', action='store_true', required=True,
                        help='confirm separate approval for isolated OpenCL inventory')
    detect.add_argument('--details', action='store_true', help='explain static capacity screening')
    commands.add_parser('worker', help='process CPU search batches from a private input pipe')
    screen = commands.add_parser('dashboard', allow_abbrev=False, help='show process statistics')
    screen.add_argument('--samples', type=int, default=1, help='1-60 samples, one second apart')
    screen.add_argument('--approved-lab', action='store_true', help='allow approved VRAM snapshots')
    commands.add_parser('route', help='read one CPU-first JSON search from stdin')
    assess = commands.add_parser('assess', help='screen paired lab measurements offline from stdin')
    assess.add_argument('--memory', action='store_true')
    discover = commands.add_parser('discover', allow_abbrev=False, help='rank anonymous CPU patterns')
    discover.add_argument('--approved-lab', required=True, action='store_true')
    discover.add_argument('--watch', action='store_true', help='repeat until interrupted')
    discover.add_argument('--learn', action='store_true', help='remember anonymous CPU baselines')
    discover.add_argument('--samples', type=int, choices=range(3, 61), default=10, metavar='3-60')
    hot = commands.add_parser('hotspots', allow_abbrev=False, help='rank visible Linux processes')
    hot.add_argument('--approved-lab', required=True, action='store_true')
    hot.add_argument('--samples', type=int, default=1, choices=range(1, 61), metavar='1-60')
    from gpu_bridge.api.application_cli import register, dispatch
    register(commands)
    from gpu_bridge.sessions import shared
    shared.register(commands)
    from gpu_bridge.api import live
    live.register(commands)
    args = parser.parse_args()
    if args.command in ('adaptive', 'operation-report'):
        live.dispatch(args, parser)
        return
    if args.command in ('session', 'send'):
        shared.dispatch(args, parser)
        return
    if args.command in ('doctor', 'run', 'compare', 'logs'):
        dispatch(args, parser)
        return
    if args.command == 'discover':
        from gpu_bridge.api.discovery import observe
        try:
            while True:
                print(json.dumps(observe(args.samples, learn=args.learn)), flush=True)
                if not args.watch:
                    break
        except KeyboardInterrupt:
            return
        except (OSError, ValueError, RuntimeError):
            parser.error('counter sampling or private history unavailable')
        return
    if args.command == 'hotspots':
        from gpu_bridge.api.workloads import hotspots
        for row in hotspots(args.samples):
            print(json.dumps(row), flush=True)
        return
    if args.command == 'assess':
        import sys
        from gpu_bridge.routing.warm_report import read_report
        try:
            report = read_report(sys.stdin.buffer, memory=args.memory)
        except (ValueError, RecursionError, OSError):
            parser.error('invalid or oversized measurement report')
        print(json.dumps(report))
        if not report['eligible']:
            raise SystemExit(1)
        return
    if args.command == 'route':
        import sys
        from gpu_bridge.api.workloads import one
        try:
            print(json.dumps(one(sys.stdin.buffer)))
        except (ValueError, RecursionError):
            parser.error('invalid search request')
        except (TimeoutError, RuntimeError):
            parser.exit(1, 'search failed\n')
        return
    if args.command == 'worker':
        import sys
        from gpu_bridge.api.bridge_runtime import serve
        raise SystemExit(serve(sys.stdin.buffer, sys.stdout))
    if args.command == 'dashboard':
        from time import sleep
        from gpu_bridge.api.bridge_runtime import Scheduler, dashboard
        if not 1 <= args.samples <= 60:
            parser.error('expected 1-60 samples')
        scheduler = Scheduler()
        for index in range(args.samples):
            if index:
                sleep(1)
            print(dashboard(scheduler, approved=args.approved_lab), flush=True)
        return
    bridge = Bridge(mode='native')
    if args.command == 'detect':
        from gpu_bridge.devices.inventory import enumerate_gpus
        try:
            rows = enumerate_gpus(approved=args.approved_lab)
        except Exception:
            # Runtime exceptions can include machine identifiers.
            parser.exit(1, 'OpenCL inventory unavailable; GPU execution remains disabled.\n')
        result = dict(devices=len(rows), dedicated_devices=sum(not row.shared for row in rows),
                      gpu_enabled=False)
        if args.details:
            from gpu_bridge.devices.inventory import assessment
            result['assessment'] = assessment(rows)
    elif args.command == 'status':
        result = dict(route='native', gpu_enabled=False)
    else:
        try:
            if args.command == 'benchmark':
                result = benchmark(bridge)
            else:
                bridge.cache('input', args.text.encode())
                counts = bridge.search('input', tuple(p.encode() for p in args.patterns))
                result = dict(route=bridge.route, counts=counts)
        except ValueError as exc:
            parser.error(str(exc))
        except (TimeoutError, RuntimeError):
            parser.exit(1, 'CPU search did not complete correctly.\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
