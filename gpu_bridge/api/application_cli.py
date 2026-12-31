"""Batch input is data only. No command or path is taken from the pipe."""

import json
import os
import shutil
import sys
import zlib
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from time import monotonic, perf_counter_ns

from gpu_bridge.routing.warm import MAX, OPS, Job, exact, native_group
from gpu_bridge.routing.warm_io import parse_job


def register(commands):
    commands.add_parser(
        "doctor", help="check optional dependencies without probing devices"
    )
    cmd = commands.add_parser(
        "run", allow_abbrev=False, help="read 1-64 JSON lines through EOF"
    )
    cmd.add_argument("--backend", choices=("auto", "native", "pocl", "gpu"),
                     help="inherit GPU_BRIDGE_SESSION when unset; native forces local CPU")
    cmd.add_argument(
        "--approved-lab",
        action="store_true",
        help="confirm isolated lab approval; GPU also requires an external five-second watchdog",
    )
    cmd.add_argument("--device", help="approved canonical PCI address (GPU only)")
    compare = commands.add_parser(
        "compare", help="compare two PNG files with optional session routing"
    )
    compare.add_argument("before")
    compare.add_argument("after")
    logs = commands.add_parser("logs", allow_abbrev=False, help="count overlapping literals on stdin")
    logs.add_argument("patterns", nargs="+")
    for adapter in (logs, compare):
        adapter.add_argument("--native", action="store_true", help="keep input in this process")


def doctor():
    return {
        "device_probe": False,
        "default": "native",
        "png": find_spec("PIL") is not None,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "pyopencl": find_spec("pyopencl") is not None,
        "numpy": find_spec("numpy") is not None,
        "operations": [*OPS, "compress", "decompress"],
    }


def compare(before, after, session_path=None, *, runtime=None):
    from PIL import Image
    from gpu_bridge.api.stream_jobs import Jobs

    jobs = Jobs(session_path) if runtime is None else runtime

    with ExitStack() as stack:
        images = []
        for name in (before, after):
            path = Path(name)
            if not path.is_file() or path.stat().st_size > 40 * MAX:
                raise ValueError("file size")
            im = stack.enter_context(Image.open(path, formats=["PNG"]))
            if (
                max(im.size) > 8192
                or im.width * im.height > 9_000_000
                or getattr(im, "n_frames", None) != 1
            ):
                raise ValueError("image dimensions")
            images.append(im)
        a, b = images
        if a.size != b.size:
            raise ValueError("different dimensions")
        stride = MAX // (4 * a.width)
        count = 0
        for y in range(0, a.height, stride):
            box = (0, y, a.width, min(a.height, y + stride))
            left, right = (im.crop(box).convert("RGBA").tobytes() for im in images)
            count += jobs.submit(Job("diff", left, right))
        return {
            **jobs.summary(),
            "different_pixels": count,
            "pixels": a.width * a.height,
            "identical": not count,
        }


def collect(stream):
    jobs = []
    remaining = 5 * MAX
    output = 0
    while line := stream.readline(remaining + 1):
        remaining -= len(line)
        if remaining < 0 or len(jobs) >= 64:
            raise ValueError("batch limit")
        j, _ = parse_job(line)
        if j.op == "resize":
            output += 4 * j.dims[2] * j.dims[3]
        if j.op == "decompress":
            output += MAX
        if j.op == "compress":
            output += len(j.data) + 1024
        if output > 4 * MAX:
            raise ValueError("output limit")
        jobs.append(j)
    if not jobs:
        raise ValueError("empty")
    return tuple(tuple(jobs[i : i + 4]) for i in range(0, len(jobs), 4))


def _cpu_worker(groups):
    from gpu_bridge.compute.resident import PoCL
    from gpu_bridge.compute.warm_cl import Engine

    engine = Engine(PoCL())
    try:
        return [engine.run(group) for group in groups]
    finally:
        engine.close()


def execute(groups, backend, device, approved):
    if backend != "native" and approved is not True:
        raise ValueError("lab approval required")
    if backend != "gpu" and device is not None:
        raise ValueError("unexpected device")
    if backend != "native" and any(j.op not in OPS for group in groups for j in group):
        raise ValueError("native only")
    if backend == "gpu":
        from gpu_bridge.devices.lab_guard import Limits
        from gpu_bridge.devices.telemetry import _slot
        from gpu_bridge.devices.warm_lab import run

        limits = Limits(_slot(device), 65, 0.5, 8 << 20, 2 << 30, 4)
        rows, status = run(groups, limits=limits, approved=approved)
        return rows, "gpu" if status == "verified" else "native"
    expected = [native_group(group) for group in groups]
    if backend == "pocl":
        from gpu_bridge.compute.candidate import isolated

        rows = isolated(_cpu_worker, (groups,), monotonic() + 15, 14)
        if exact(rows, expected):
            # Child rows can alias even when all their values are correct.
            return expected, "pocl"
    return expected, "native"


def dispatch(args, parser):
    start = perf_counter_ns()
    try:
        if args.command == "doctor":
            report = doctor()
        elif args.command in ("compare", "logs"):
            path = None if args.native else os.environ.get("GPU_BRIDGE_SESSION")
            if args.command == "compare":
                report = compare(args.before, args.after, path)
            else:
                from gpu_bridge.api.stream_jobs import logs

                report = logs(sys.stdin.buffer, args.patterns, path)
        else:
            path = os.environ.get("GPU_BRIDGE_SESSION")
            if args.backend is None:
                args.backend = "auto" if path and not args.approved_lab else "native"
            if args.backend == "auto":
                if args.device is not None or args.approved_lab:
                    parser.error("automatic clients cannot set device or lab policy")
                from gpu_bridge.routing.automatic import route as automatic_route

                report = automatic_route(collect(sys.stdin.buffer), path)
            elif args.backend != "native" and not args.approved_lab:
                parser.error("OpenCL requires --approved-lab")
            else:
                if args.backend == "gpu":
                    from gpu_bridge.devices.telemetry import _slot

                    _slot(args.device)
                groups = collect(sys.stdin.buffer)
                rows, route = execute(groups, args.backend, args.device, args.approved_lab)
                report = {
                    "route": route,
                    "requested": args.backend,
                    "fallback": route != args.backend,
                    "results": [
                        {"hex": v.hex()} if type(v) is bytes else v
                        for row in rows
                        for v in row
                    ],
                }
    except (ValueError, KeyError, TypeError, RecursionError, zlib.error):
        parser.error("invalid input, dimensions, device or batch limit")
    except ImportError:
        parser.exit(1, "missing dependency; see gpu-bridge doctor\n")
    except Exception:  # noqa: BLE001 - do not leak paths or hardware identifiers
        parser.exit(
            1, "operation stopped; check files, dependencies and lab safety limits\n"
        )
    report["elapsed_ns"] = perf_counter_ns() - start
    print(json.dumps(report))
