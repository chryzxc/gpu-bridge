"""Line-oriented lab adapter: answers on stdout, operation events on stderr."""
import json
import sys
from collections import Counter

from gpu_bridge.routing.adaptive import Adaptive
from gpu_bridge.routing.warm import ALL_OPS, MAX
from gpu_bridge.routing.warm_io import decode_request, parse_object


def stream(runtime, source, output):
    for _ in range(256):
        line = source.readline(4 * MAX + 4097)
        if not line:
            return
        if len(line) > 4 * MAX + 4096:
            raise ValueError('oversize frame')
        obj = decode_request(line)
        obj.setdefault('op', 'auto' if any(obj.get(k) for k in ('keys', 'dims', 'other')) else 'sum')
        job, _ = parse_object(obj)
        result = runtime.apply(job)
        reply = {'hex': result.hex()} if type(result) is bytes else {'result': result}
        print(json.dumps(reply), file=output, flush=True)
    if source.read(1):
        raise ValueError('frame limit')


def report(source):
    operations, routes, reasons, candidates = Counter(), Counter(), Counter(), Counter()
    checks = Counter()
    invalid = gaps = 0
    last = 0
    while line := source.readline(4097):
        if len(line) > 4096:
            raise ValueError('oversize event')
        try:
            row = decode_request(line)
            op, route, reason = row['op'], row['route'], row['reason']
            seq, backend = row['sequence'], row['backend']
            if (row['event'] != 'operation' or op not in ALL_OPS
                    or backend not in ('native', 'pocl', 'gpu')
                    or type(seq) is not int or seq < 1 or type(row['checked']) is not bool
                    or type(reason) is not str or reason not in {
                        'candidate', 'unsupported', 'small', 'shortcut', 'disabled', 'expired',
                        'unobserved', 'idle', 'pressure',
                        'budget', 'not-faster', 'fallback', 'calibration', 'recheck', 'qualified',
                        'failed', 'fault', 'native-only', 'reused', 'stopped'}
                    or route not in ('cpu', 'error', 'pocl', 'gpu')
                    or (route in ('gpu', 'pocl') and (route != backend or reason != 'qualified'
                                                     or row['checked'] or row['cpu_ns'] is not None))
                    or (row['checked'] and (backend == 'native' or route != 'cpu'))):
                raise ValueError('event')
        except (KeyError, ValueError, TypeError, RecursionError):
            invalid += 1
            continue
        if seq <= last:
            gaps += 1
        else:
            gaps += seq - last - 1
        last = seq
        operations[op] += 1
        routes[route] += 1
        reasons[reason] += 1
        if reason == 'candidate':
            candidates[op] += 1
        if row['checked']:
            checks[backend] += 1
    actions = []
    if gaps or invalid:
        actions.append('check-event-collection')
    if reasons['fallback'] or reasons['failed']:
        actions.append('investigate-failures-before-promotion')
    if candidates:
        actions.append('profile-candidates-in-isolation')
    if reasons['small']:
        actions.append('evaluate-batching-small-inputs')
    if reasons['not-faster']:
        actions.append('keep-slow-shapes-on-cpu')
    return dict(operations=operations, routes=routes, reasons=reasons, checks=checks, actions=actions,
                shadow_candidates=candidates, invalid=invalid, sequence_anomalies=gaps,
                cpu_saved_ns=None)


def register(commands):
    auto = commands.add_parser('adaptive', allow_abbrev=False, help='stream up to 256 jobs')
    auto.add_argument('--backend', choices=('native', 'pocl', 'gpu'), default='native')
    auto.add_argument('--approved-lab', action='store_true')
    auto.add_argument('--device')
    adapters = auto.add_mutually_exclusive_group()
    adapters.add_argument('--logs', nargs='+', metavar='LITERAL')
    adapters.add_argument('--compare', nargs=2, metavar=('BEFORE', 'AFTER'))
    auto.add_argument('--promote', action='store_true', help='permit sampled rather than full checks')
    commands.add_parser('operation-report', help='summarize one JSONL event stream')


def dispatch(args, parser):
    try:
        if args.command == 'operation-report':
            print(json.dumps(report(sys.stdin.buffer)))
        else:
            with Adaptive(backend=args.backend, approved=args.approved_lab, device=args.device,
                          promote=args.promote, events=sys.stderr) as runtime:
                if args.logs:
                    from gpu_bridge.api.stream_jobs import logs
                    print(json.dumps(logs(sys.stdin.buffer, args.logs, None, runtime=runtime)))
                elif args.compare:
                    from gpu_bridge.api.application_cli import compare
                    print(json.dumps(compare(*args.compare, runtime=runtime)))
                else:
                    stream(runtime, sys.stdin.buffer, sys.stdout)
    except (ImportError, OSError, KeyError, TypeError, ValueError, RecursionError, RuntimeError):
        parser.exit(2, 'invalid policy, input or stream failure\n')
