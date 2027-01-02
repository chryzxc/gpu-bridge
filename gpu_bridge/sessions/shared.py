"""Foreground, same-user batch broker for trusted lab applications."""

import json
import os
import socket
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from time import monotonic, perf_counter_ns, time_ns

from gpu_bridge.sessions.shared_protocol import MAX_SECONDS, checked_reply, p95_index, submission
from gpu_bridge.sessions.shared_worker import Worker, child
from gpu_bridge.devices.telemetry import _slot
from gpu_bridge.routing.warm import MAX, Job, Router
from gpu_bridge.routing.warm_io import decode_request


class Session:
    def __init__(
        self,
        backend="native",
        *,
        approved=False,
        seconds=30,
        device=None,
        target=child,
        timeout=8,
        batch_wait_ms=0,
        events=None,
        observe=None,
        verified_result=False,
        min_candidate_bytes=0,
    ):
        if (
            type(backend) is not str or backend not in MAX_SECONDS
            or type(seconds) is not int
            or not 1 <= seconds <= MAX_SECONDS[backend]
        ):
            raise ValueError("backend or duration")
        if backend != "native" and approved is not True:
            raise PermissionError("approved lab required")
        if backend == "gpu":
            _slot(device)
        elif device is not None:
            raise ValueError("unexpected device")
        self.end = monotonic() + seconds
        self.worker = Worker(backend, device, self.end, target, timeout)
        self.open_ns = None
        self.events = events
        self.sequence = self.dropped = 0
        self.stop = self.worker.cancelled
        budget = self.worker.budget
        self.router = Router(
            self.open if backend != "native" else None,
            fits=budget.fits if budget is not None else None,
            calibrate=True,
            idle=0.05,
            batch_wait_ms=batch_wait_ms,
            retain=True,
            cancelled=self.stop,
            fault=self.worker.fault,
            end=self.end,
            observer=self._event if events is not None else None,
            observe=observe,
            verified_result=verified_result,
            min_candidate_bytes=min_candidate_bytes,
            acceptance=self.worker.acceptance,
        )

    def _event(self, rec):
        self.sequence += 1
        row = {key: rec[key] for key in ('op', 'bytes', 'reason', 'cpu_ns', 'queue_ns', 'total_ns')}
        row.update(event='operation', sequence=self.sequence, at_ns=time_ns(),
                   backend=self.worker.backend, checked=rec['route'] == 'verified',
                   route='cpu', batch=rec.get('batch'), batch_dispatch_ns=rec.get('device_ns'),
                   dropped_before=self.dropped, cpu_saved_ns=None)
        try:
            print(json.dumps(row), file=self.events, flush=True)
        except Exception:
            self.dropped += 1

    def open(self):
        start = perf_counter_ns()
        try:
            self.worker.start()
            return self.worker
        finally:
            self.open_ns = perf_counter_ns() - start

    def submit(self, job, source="app"):
        if self.stop.is_set() or monotonic() >= self.end:
            raise TimeoutError()
        return self.router.submit(job, source=source)

    def __enter__(self):
        return self

    def cancel(self):
        self.worker.cancel()

    def __exit__(self, *args):
        self.cancel()
        self.router.close(timeout=1)

    def status(self):
        rows = self.router.history.copy()
        last = rows[-1].copy() if rows else None
        totals = sorted(row["total_ns"] for row in rows)
        w = self.worker
        budget = w.budget.remaining() if w.budget is not None else None
        temp, busy = w.telemetry()
        # A mismatch can disable routing while the worker is still sampling.
        # Read both sticky failure flags after taking the sensor snapshot.
        failed = self.router.failed or w.fault.is_set()
        if failed:
            temp = busy = None
        return {
            "backend": w.backend,
            "gpu_budget": budget,
            "completed": len(rows),
            "reasons": dict(Counter(row["reason"] for row in rows)),
            "operations": dict(Counter(row["op"] for row in rows)),
            "p95_total_ns": totals[p95_index(len(totals))] if totals else None,
            "queued": self.router.q.qsize(),
            "batch_wait_ms": self.router.batch_wait_ms,
            "verified": sum(x["route"] == "verified" for x in rows),
            "fallbacks": sum("fallback" in x for x in rows),
            "discarded": sum(x.get("stage") == "post-dispatch" for x in rows),
            "vetoed": sum(x.get("stage") == "pre-dispatch" for x in rows),
            "failed": failed,
            "starts": w.starts,
            "uploads": w.uploads,
            "launches": w.launches,
            "startup_ns": self.open_ns,
            "gpu_busy_pct": busy,
            "temperature_c": temp,
            "cpu_saved_ns": None,
            "last": last,
            "remaining_s": round(max(0, self.end - monotonic()), 2),
        }


FRAME_LIMIT = 4 * MAX + 4096


def _remaining(end):
    seconds = end - monotonic()
    if seconds <= 0:
        raise TimeoutError()
    return seconds


def _binary_search(raw):
    if len(raw) < 9 or raw[:4] != b"\0GB1" or not 1 <= raw[8] <= 16:
        raise ValueError("invalid search header")
    length = int.from_bytes(raw[4:8], "big")
    pos = 9
    keys = []
    for _ in range(raw[8]):
        if pos >= len(raw) or not 1 <= raw[pos] <= 32:
            raise ValueError("invalid literal length")
        stop = pos + 1 + raw[pos]
        keys.append(bytes(raw[pos + 1:stop]))
        pos = stop
    if not 1 <= length <= MAX or len(raw) != pos + length:
        raise ValueError("invalid search length")
    return Job("search", bytes(memoryview(raw)[pos:]), keys=tuple(keys))


def receive(sock, *, end=None, binary=False):
    if end is None:
        end = monotonic() + sock.gettimeout()
    line = bytearray()
    limit = FRAME_LIMIT
    raw = False
    while len(line) <= limit:
        sock.settimeout(_remaining(end))
        block = sock.recv(min(65536, limit + 1 - len(line)))
        if not block:
            if raw:
                return _binary_search(line)
            break
        if binary and not line and block.startswith(b"\0"):
            raw = True
            limit = MAX + 9 + 16 * 33
        line.extend(block)
        if raw:
            continue
        newline = block.find(b"\n")
        if newline >= 0:
            # A single recv can contain several lines. Never let the JSON
            # decoder treat an earlier frame boundary as whitespace.
            if newline != len(block) - 1:
                raise ValueError("invalid frame")
            break
    if raw or not line.endswith(b"\n") or len(line) > limit:
        raise ValueError("invalid frame")
    return line


def exchange(path, request, *, deadline=None):
    start = perf_counter_ns()
    if type(request) is not dict:
        raise ValueError("expected object")
    frame = json.dumps(request, allow_nan=False).encode() + b"\n"
    if len(frame) > FRAME_LIMIT:
        raise ValueError("invalid frame")
    encoded = perf_counter_ns()
    end = monotonic() + 12
    if deadline is not None:
        end = min(end, deadline)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(_remaining(end))
        sock.connect(path)
        if deadline is not None:
            # Authenticate the connected endpoint before transmitting payloads.
            import struct

            creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            if struct.unpack("3i", creds)[1] != os.geteuid():
                raise PermissionError("unexpected session owner")
        sock.settimeout(_remaining(end))
        sock.sendall(frame)
        payload = receive(sock, end=end)
    received = perf_counter_ns()
    try:
        reply = checked_reply(frame, payload)
    except RecursionError as exc:
        raise ValueError("excessive reply nesting") from exc
    decoded = perf_counter_ns()
    # Only this side observes the round trip. Never attribute the difference
    # from server total to transport alone, or use it as a CPU savings claim.
    if isinstance(reply.get("receipt"), dict):
        reply["receipt"].update(
            client_ns=decoded - start,
            client_encode_ns=encoded - start,
            client_decode_ns=decoded - received,
        )
    return reply


def handle(conn, session, slots):
    try:
        with conn:
            conn.settimeout(1)
            try:
                frame = receive(conn, binary=True)
                if isinstance(frame, Job):
                    obj = {}
                else:
                    obj = decode_request(frame)
                    frame = None
                if len(obj) == 1 and obj.get("status") is True:
                    reply = session.status()
                elif len(obj) == 1 and obj.get("stop") is True:
                    session.cancel()
                    reply = {"stopping": True}
                else:
                    if frame is not None:
                        job, source, receipt = frame, "node-build", False
                    else:
                        job, source, receipt = submission(obj)
                    future = session.submit(job, source)
                    try:
                        result = future.result(timeout=11)
                    except (FutureTimeout, TimeoutError):
                        if not future.cancel() and not future.done():
                            session.cancel()
                        raise
                    reply = (
                        {"hex": result.hex()}
                        if type(result) is bytes
                        else {"result": result}
                    )
                    if receipt:
                        # Global history may already refer to a different client.
                        reply["receipt"] = dict(
                            future.receipt, backend=session.worker.backend
                        )
            except Exception:  # noqa: BLE001 - isolate malformed requests or telemetry failures
                reply = {"error": "invalid, expired or busy"}
            # receive() tightens the read timeout on each fragment. Do not
            # accidentally reuse a near-zero read budget for the response.
            conn.settimeout(1)
            conn.sendall(json.dumps(reply).encode() + b"\n")
    except OSError:
        pass
    finally:
        slots.release()


def serve(session):
    with TemporaryDirectory(prefix="gb-") as folder, socket.socket(socket.AF_UNIX) as server:
        path = os.path.join(folder, "queue")
        server.bind(path)
        server.listen(8)
        print(json.dumps({"socket": path}), flush=True)
        serve_listener(session, server)


def serve_listener(session, server):
    """The caller owns the listener; all accepted connections drain before exit."""
    slots = BoundedSemaphore(8)
    with ThreadPoolExecutor(8) as pool:
        server.settimeout(0.05)
        count = 0
        while count < 256 and not session.stop.is_set() and monotonic() < session.end:
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            count += 1
            if slots.acquire(False):
                pool.submit(handle, conn, session, slots)
            else:
                conn.close()


def register(commands):
    s = commands.add_parser("session", allow_abbrev=False)
    s.add_argument("--backend", choices=tuple(MAX_SECONDS), default="native")
    s.add_argument("--seconds", type=int, default=30)
    s.add_argument(
        "--batch-wait-ms", type=int, choices=range(5), default=0,
        help="wait up to 0-4 ms for device peers; default: drain ready jobs only",
    )
    s.add_argument("--device")
    s.add_argument("--events", action="store_true", help="completion JSONL on stderr")
    s.add_argument("--approved-lab", action="store_true")
    c = commands.add_parser("send", allow_abbrev=False)
    c.add_argument("path")
    c.add_argument("mode", choices=["logs", "rgba", "json", "status", "stop", "watch"])
    c.add_argument("patterns", nargs="*", help="logs only: 1-16 patterns of 1-32 UTF-8 bytes each")
    c.add_argument(
        "--receipt", action="store_true", help="include routing and timing for this job"
    )


def dispatch(args, parser):
    try:
        if args.command == "session":
            with Session(
                args.backend,
                approved=args.approved_lab,
                seconds=args.seconds,
                batch_wait_ms=args.batch_wait_ms,
                events=sys.stderr if args.events else None,
                device=args.device,
            ) as session:
                serve(session)
            return
        mode = args.mode
        if args.receipt and mode not in ("json", "logs", "rgba"):
            parser.error("--receipt requires a job")
        if mode == "logs":
            if not 1 <= len(args.patterns) <= 16:
                parser.error("logs requires 1-16 patterns")
            patterns = [pattern.encode("utf-8") for pattern in args.patterns]
            if any(not 1 <= len(pattern) <= 32 for pattern in patterns):
                parser.error("each pattern must be 1-32 UTF-8 bytes")
        elif args.patterns:
            parser.error("only logs accepts patterns")
        if mode == "watch":
            from time import sleep

            for _ in range(60):
                row = exchange(args.path, {"status": True})
                print(json.dumps(row), flush=True)
                if "error" in row:
                    parser.exit(1)
                if row["remaining_s"] <= 1:
                    return
                sleep(1)
            return
        if mode in ("status", "stop"):
            request = {mode: True}
        elif mode == "json":
            line = sys.stdin.buffer.readline(FRAME_LIMIT + 1)
            if len(line) > FRAME_LIMIT:
                raise ValueError()
            request = decode_request(line)
            submission(request)
        else:
            limit = MAX if mode == "logs" else 2 * MAX
            data = sys.stdin.buffer.read(limit + 1)
            if len(data) > limit:
                raise ValueError()
            if mode == "logs":
                request = {
                    "op": "search",
                    "data": data.hex(),
                    "keys": [pattern.hex() for pattern in patterns],
                }
            else:
                half = len(data) // 2
                request = {
                    "op": "diff",
                    "data": data[:half].hex(),
                    "other": data[half:].hex(),
                }
        if args.receipt:
            request["receipt"] = True
        reply = exchange(args.path, request)
        print(json.dumps(reply))
        if "error" in reply:
            parser.exit(1)
    except (ValueError, KeyError, TypeError, RecursionError, OSError, PermissionError):
        parser.error("invalid request or unavailable session")
