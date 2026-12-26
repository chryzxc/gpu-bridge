"""Wire contracts for a trusted, same-user broker. No work is submitted here."""

from binascii import unhexlify
from types import MappingProxyType

from shared_worker import GPUAllowance
from warm import ALL_OPS, HISTORY_LIMIT, MAX, OPS, is_shortcut
from warm_io import decode_request, parse_object

MAX_SECONDS = MappingProxyType({"native": 60, "pocl": 60, "gpu": 4})


def submission(obj):
    fields = obj.copy()
    receipt = fields.pop("receipt", False)
    if type(receipt) is not bool:
        raise ValueError("expected boolean receipt")
    job, source = parse_object(fields)
    return job, source, receipt


def _unsigned(value):
    return type(value) is int and value >= 0


def _valid_result(job, value):
    if job.op == "search":
        if type(value) is not list or len(value) != len(job.keys):
            return False
        counts = {}
        for key, count in zip(job.keys, value):
            if not _unsigned(count) or count > max(0, len(job.data) - len(key) + 1):
                return False
            if counts.setdefault(key, count) != count:
                return False
        return True
    if job.op == "sum":
        return _unsigned(value) and value <= 255 * len(job.data)
    if job.op == "diff":
        return (
            _unsigned(value) and value <= len(job.data) // 4
            and (value == 0) == (job.data == job.other)
        )
    if type(value) is not str:
        return False
    if job.op == "resize":
        size_ok = len(value) == 8 * job.dims[2] * job.dims[3]
    elif job.op == "compress":
        size_ok = 0 < len(value) <= 2 * (MAX + 1024)
    else:
        # A valid compressed stream may expand to an empty buffer.
        size_ok = job.op == "decompress" and len(value) <= 2 * MAX
    if not size_ok:
        return False
    binary = unhexlify(value)  # Reject whitespace, odd lengths and non-hex characters.
    return job.op != "resize" or not is_shortcut(job) or binary == job.data


def _valid_receipt(job, result, row):
    fields = {"backend", "op", "bytes", "route", "reason", "cpu_ns", "queue_ns", "total_ns"}
    if type(row) is not dict or not fields <= row.keys():
        return False
    backend, reason = row["backend"], row["reason"]
    if (
        type(backend) is not str or backend not in MAX_SECONDS
        or row["op"] != job.op or type(row["bytes"]) is not int or row["bytes"] != len(job.data)
        or not all(_unsigned(row[k]) for k in ("queue_ns", "cpu_ns", "total_ns"))
    ):
        return False
    remaining = row["total_ns"] - row["queue_ns"] - row["cpu_ns"]
    candidate = backend != "native" and job.op in OPS
    # The budget precedes shortcuts. We know the initial allowance, not
    # what other clients spent. Each additional job needs at least one byte.
    fits = backend != "gpu" or job.device_bytes <= MAX
    shortcut = is_shortcut(job, result)
    eligible = candidate and fits and not shortcut
    if row["route"] == "verified":
        return (
            eligible and reason in ("qualified", "calibration")
            and row.keys() == fields | {"batch", "cold", "device_ns"}
            and type(row["batch"]) is int and 1 <= row["batch"] <= 4
            and (backend != "gpu" or job.device_bytes + row["batch"] - 1 <= MAX)
            and type(row["cold"]) is bool and not (row["cold"] and reason == "qualified")
            and _unsigned(row["device_ns"]) and row["device_ns"] <= remaining
        )
    if row["route"] != "cpu" or remaining < 0:
        return False
    if reason == "fallback":
        return (eligible and row.keys() == fields | {"fallback"}
                and type(row["fallback"]) is str and bool(row["fallback"]))
    return row.keys() == fields and (
        reason in ("reused", "stopped", "fault")
        or (reason == "native-only" and not candidate)
        or (eligible and reason == "not-faster")
        or (candidate and fits and shortcut and reason == "shortcut")
        or (candidate and backend == "gpu" and reason == "budget")
    )


def _valid_budget(backend, budget):
    if backend != "gpu":
        return budget is None
    if type(budget) is not dict or budget.keys() != {"bytes_left", "groups_left"}:
        return False
    size, groups = budget["bytes_left"], budget["groups_left"]
    if not (_unsigned(size) and _unsigned(groups) and groups <= GPUAllowance.GROUP_LIMIT):
        return False
    used = GPUAllowance.GROUP_LIMIT - groups
    # Each committed group costs at least one byte. A debit can precede a
    # completion or survive a failed send, so don't match it to history.
    return size == MAX if not used else size <= MAX - used


_CANDIDATE_REASONS = {"calibration", "qualified", "fallback", "shortcut", "not-faster", "budget"}
_REASONS = _CANDIDATE_REASONS | {"reused", "native-only", "fault", "stopped"}


def _valid_history(reply, backend):
    # Partial snapshots are allowed. All supplied histograms come from the
    # same copy of the completion deque, unlike live worker and queue data.
    total = reply.get("completed")
    if "completed" in reply and (not _unsigned(total) or total > HISTORY_LIMIT):
        return False
    for field, allowed in (("operations", ALL_OPS), ("reasons", _REASONS)):
        if field not in reply:
            continue
        counts = reply[field]
        if type(counts) is not dict or not all(
            key in allowed and _unsigned(n) and n > 0 for key, n in counts.items()
        ):
            return False
        size = sum(counts.values())
        if size > HISTORY_LIMIT or (total is not None and size != total):
            return False
        total = size

    if "p95_total_ns" in reply:
        p95 = reply["p95_total_ns"]
        if p95 is not None and not _unsigned(p95):
            return False
        if total is not None and (total == 0) != (p95 is None):
            return False

    verified, fallbacks = reply.get("verified", 0), reply.get("fallbacks", 0)
    if not _unsigned(verified) or not _unsigned(fallbacks):
        return False
    required = verified + fallbacks
    if "reasons" in reply:
        reasons = reply["reasons"]
        wins = reasons.get("calibration", 0) + reasons.get("qualified", 0)
        if "verified" in reply and verified != wins:
            return False
        if "fallbacks" in reply and fallbacks != reasons.get("fallback", 0):
            return False
        if "budget" in reasons and backend != "gpu":
            return False
        required = sum(reasons.get(key, 0) for key in _CANDIDATE_REASONS)
    if required and "p95_total_ns" in reply and reply["p95_total_ns"] is None:
        return False
    if backend == "native":
        return required == 0
    if "operations" not in reply:
        return required <= (total if total is not None else HISTORY_LIMIT)
    operations = reply["operations"]
    eligible = sum(operations.get(op, 0) for op in OPS)
    reasons = reply.get("reasons", {})
    # A sum is a candidate operation but has no shortcut.
    return (
        required <= eligible
        and reasons.get("native-only", 0) <= sum(operations.values()) - eligible
        and reasons.get("shortcut", 0) <= eligible - operations.get("sum", 0)
    )


def _valid_status(reply):
    backend, left = reply.get("backend"), reply.get("remaining_s")
    return (
        type(backend) is str and backend in MAX_SECONDS
        and type(left) in (int, float) and 0 <= left <= MAX_SECONDS[backend]
        and not reply.keys() & {"stop", "stopping", "status", "result", "hex", "receipt"}
        and reply.get("cpu_saved_ns") is None
        and ("gpu_budget" not in reply or _valid_budget(backend, reply["gpu_budget"]))
        and _valid_history(reply, backend)
    )


def checked_reply(frame, payload):
    """Check shape and bounds, not the truth of the result or timing claims."""
    reply = decode_request(payload)
    if "error" in reply:
        # The server can reject a malformed job without a parseable operation.
        if len(reply) == 1 and type(reply["error"]) is str and reply["error"].strip():
            return reply
        raise ValueError("invalid broker error")

    # Match the actual bytes sent, not caller-owned lists that could change
    # while the socket is blocked. Use the broker's alias and auto resolution.
    request = decode_request(frame)
    if len(request) == 1 and request.get("stop") is True:
        valid = len(reply) == 1 and reply.get("stopping") is True
    elif len(request) == 1 and request.get("status") is True:
        valid = _valid_status(reply)
    else:
        try:
            job, _, receipt = submission(request)
        except (KeyError, TypeError) as exc:
            raise ValueError("unexpected job success") from exc
        key = "hex" if job.op in ("resize", "compress", "decompress") else "result"
        fields = {key, "receipt"} if receipt else {key}
        valid = (
            reply.keys() == fields and _valid_result(job, reply[key])
            and (not receipt or _valid_receipt(job, reply[key], reply["receipt"]))
        )
    if not valid:
        raise ValueError("unexpected broker reply")
    return reply
