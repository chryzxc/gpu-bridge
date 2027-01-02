"""Wire contracts for a trusted, same-user broker. No work is submitted here."""

from binascii import unhexlify
from itertools import combinations
from types import MappingProxyType

from gpu_bridge.sessions.shared_worker import GPU_TEMP_LIMIT, GPUAllowance
from gpu_bridge.routing.warm import ALL_OPS, HISTORY_LIMIT, MAX, MIN_WARM_SAMPLES, OPS, is_shortcut
from gpu_bridge.routing.warm_io import decode_request, parse_object

_MAX_BATCH = 4
MAX_SECONDS = MappingProxyType({"native": 60, "pocl": 60, "gpu": 4})

_VERIFIED_REASONS = {"calibration", "qualified"}
_ATTEMPT_REASONS = _VERIFIED_REASONS | {"fallback"}
_CANDIDATE_REASONS = _ATTEMPT_REASONS | {"shortcut", "not-faster", "budget", "small", "idle", "pressure", "unobserved"}
_REASONS = _CANDIDATE_REASONS | {"reused", "native-only", "fault", "stopped"}


def submission(obj):
    fields = obj.copy()
    receipt = fields.pop("receipt", False)
    if type(receipt) is not bool:
        raise ValueError("expected boolean receipt")
    job, source = parse_object(fields)
    return job, source, receipt


def _unsigned(value):
    return type(value) is int and value >= 0


def p95_index(count):
    """Zero-based nearest-rank index for a nonempty completion window."""
    return (95 * count - 1) // 100


def _valid_batch(row):
    batch = row.get("batch", 1)
    return type(batch) is int and 1 <= batch <= _MAX_BATCH


def _elapsed_floor(row, reason):
    """Return a lower bound for a partial timing record, or None on conflict."""
    stages = ("queue_ns", "cpu_ns", "device_ns")
    if not all(_unsigned(row[key]) for key in (*stages, "total_ns") if key in row):
        return None
    # Every attempt needs a positive CPU time. A qualified job also had
    # to beat the veto against an earlier positive integer dispatch time:
    # 5 * device < 4 * cpu is impossible with just one CPU tick.
    minimum_cpu = 2 if reason == "qualified" else int(reason in _ATTEMPT_REASONS)
    cpu = row.get("cpu_ns", minimum_cpu)
    batch = row.get("batch", 1)
    # The whole group is queued before any reference runs. Each dispatched
    # peer took at least one CPU tick. Earlier peers may already be included
    # in queue_ns; later ones run before dispatch. Do not add them twice.
    waiting = max(row.get("queue_ns", 0), batch - 1)
    minimum = waiting + cpu + row.get("device_ns", 0)
    elapsed = row.get("total_ns", minimum)
    if cpu < minimum_cpu or elapsed < minimum:
        return None
    return elapsed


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
        or type(reason) is not str or not _valid_batch(row) or _elapsed_floor(row, reason) is None
    ):
        return False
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
            and (backend != "gpu" or job.device_bytes + row["batch"] - 1 <= MAX)
            and type(row["cold"]) is bool and not (row["cold"] and reason == "qualified")
        )
    if row["route"] != "cpu":
        return False
    if reason == "fallback":
        return (eligible and row.keys() in (fields | {"fallback"}, fields | {"fallback", "stage"})
                and type(row["fallback"]) is str and bool(row["fallback"])
                and ("stage" not in row or (row["stage"] == "post-dispatch"
                     and row["fallback"] in ("idle", "pressure", "unobserved"))))
    if reason in ("idle", "pressure", "unobserved"):
        return (candidate and fits and not shortcut and row.keys() == fields | {"stage"}
                and row["stage"] == "pre-dispatch")
    return row.keys() == fields and (
        reason in ("reused", "stopped", "fault")
        or (reason == "native-only" and not candidate)
        or (eligible and reason == "not-faster")
        or (candidate and fits and shortcut and reason == "shortcut")
        or (candidate and backend == "gpu" and reason == "budget")
        or (candidate and fits and not shortcut and reason == "small")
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


def _training_limit(count, p95, latest_ns, attempts, wins, latest_won):
    """Upper bound on trained operations; negative means inconsistent timings."""
    if p95 is None or p95 >= 3:
        return len(OPS)
    # The latest row is already excluded from attempts and wins. Reserve
    # its slot first, even when it ran entirely on the CPU.
    tail = count - 1 - p95_index(count) - int(latest_ns > p95)
    if p95 == 0:
        # All attempts, including any training, are already above p95.
        return len(OPS) if attempts <= tail else -1
    if p95 == 1:
        # Both the qualifying samples and every win exceed one tick.
        return min(len(OPS), (tail - wins) // MIN_WARM_SAMPLES)
    if count == HISTORY_LIMIT:
        return len(OPS)  # A rolled window may omit all warm observations.

    # At two ticks only the last win in a bucket can fit at or below p95.
    # Earlier wins either supplied positive device times for the next win
    # or shared its batch and waited for another CPU reference. An extra
    # bucket costs more training rows than the one exemption it could add.
    # A known latest win takes its bucket's exemption, even if we already
    # reserved its actual duration above. Only earlier wins remain to count.
    for trained in range(len(OPS), 0, -1):
        earlier = max(0, wins + int(latest_won) - trained)
        if trained * MIN_WARM_SAMPLES + earlier <= tail:
            return trained
    return 0


def _fits_qualifications(operations, spare, limit, wins, latest):
    """Assign wins to trained operations, not to individual timing buckets."""
    # Only four candidate operations. Try their subsets, never individual
    # histories. One operation can qualify many times after training once.
    limit = min(limit, wins + int(latest is not None))
    for size in range(1, limit + 1):
        for group in combinations(OPS, size):
            if latest is not None and latest not in group:
                continue
            # Every selected operation needs its own warm observations and
            # one win, unless that win was reserved as the latest completion.
            needed = {key: MIN_WARM_SAMPLES + int(key != latest) for key in group}
            if any(operations.get(key, 0) < n for key, n in needed.items()):
                continue
            if sum(n for key, n in needed.items() if key != "sum") > spare:
                continue
            # Shortcuts consume non-sum rows. All remaining wins can share
            # whatever capacity the selected operations have left.
            available = min(spare, sum(operations[key] for key in group if key != "sum"))
            if "sum" in group:
                available += operations["sum"]
            if available >= size * MIN_WARM_SAMPLES + wins:
                return True
    return False


def _fits_remainder(reply, backend, slots, op=None, reason=None, latest_ns=0):
    """Can the other completions fit after reserving the latest row, if known?"""
    reasons = reply.get("reasons", {}).copy()
    last = reply.get("last") or {}
    # The first dispatch is cold and does not train the policy. Before the
    # window rolls over, the first qualified job also needs separate warm
    # calibration dispatches in its own bucket. A later row cannot train it.
    count = slots + int(reason is not None)
    complete = count < HISTORY_LIMIT
    qualified = complete and (reason == "qualified" or "qualified" in reasons)
    prior = int(complete and last.get("cold") is False)
    if qualified:
        prior = 1 + MIN_WARM_SAMPLES
    if "reasons" in reply:
        if reason is not None:
            reasons[reason] -= 1
        if reasons.get("calibration", 0) < prior:
            return False
        attempts = sum(reasons.get(key, 0) for key in _ATTEMPT_REASONS)
        required = sum(reasons.get(key, 0) for key in _CANDIDATE_REASONS)
    else:
        # Without a histogram only the supplied totals constrain earlier rows.
        win, miss = int(reason in _VERIFIED_REASONS), int(reason == "fallback")
        verified = reply.get("verified", win + prior) - win
        fallbacks = reply.get("fallbacks", miss) - miss
        if verified < prior or fallbacks < 0:
            return False
        attempts = required = verified + fallbacks
    wins = reasons.get("qualified", 0)
    limit = _training_limit(count, reply.get("p95_total_ns"), latest_ns, attempts,
                            wins, reason == "qualified")
    if limit < int(qualified):
        return False
    if backend == "native":
        return required == 0
    # Reuse completes before a fallback in the same group. Later groups
    # start empty: reserve a same-operation CPU reference marked fault.
    after_fallback = reason == "reused" and ("fallback" in reasons or reply.get("fallbacks"))
    if after_fallback:
        if "reasons" in reply and "fault" not in reasons:
            return False
        slots -= 1
    if "operations" not in reply:
        return required <= slots
    operations = reply["operations"].copy()
    if op is not None:
        operations[op] -= 2 if after_fallback else 1
        if operations[op] < 0:
            return False
    eligible = sum(operations.get(key, 0) for key in OPS)
    if required > eligible or reasons.get("native-only", 0) > slots - eligible:
        return False
    # A sum is a candidate operation but has no shortcut.
    spare = eligible - operations.get("sum", 0) - reasons.get("shortcut", 0)
    if spare < 0 or not qualified:
        return spare >= 0
    # The cold start may belong to any candidate operation but cannot train.
    warm_slots = reasons.get("calibration", prior) - 1
    limit = min(limit, warm_slots // MIN_WARM_SAMPLES)
    latest = op if reason == "qualified" else None
    return _fits_qualifications(operations, spare, limit, wins, latest)


def _fits_last(reply, backend, slots, last):
    if not slots:
        return False
    if "fallback" in last and (type(last["fallback"]) is not str or not last["fallback"]):
        return False
    if "stage" in last:
        if last["stage"] == "post-dispatch":
            if (last.get("reason") != "fallback" or last.get("fallback") not in
                    ("idle", "pressure", "unobserved") or reply.get("discarded", 1) < 1):
                return False
        elif last["stage"] == "pre-dispatch":
            if last.get("reason") not in ("idle", "pressure", "unobserved") or reply.get("vetoed", 1) < 1:
                return False
        else:
            return False
    if not _valid_batch(last):
        return False
    if "cold" in last and type(last["cold"]) is not bool:
        return False
    dispatched = last.keys() & {"batch", "cold", "device_ns"}
    # A partial last row needs one possible pairing, not a guessed default.
    # Only the fixed reason and operation vocabularies are searched.
    reasons = reply.get("reasons", {})
    if last.get("cold"):
        # While this first batch is completing, every verification so far
        # belongs to it. Some peers may not have published their rows yet.
        wins = reply.get("verified", reasons.get("calibration", 0))
        if "qualified" in reasons or wins > last.get("batch", _MAX_BATCH):
            return False
    for reason in reply.get("reasons", _REASONS):
        if last.get("reason", reason) != reason or ("fallback" in last and reason != "fallback"):
            continue
        route = "verified" if reason in _VERIFIED_REASONS else "cpu"
        if (dispatched and route != "verified") or (reason == "qualified" and last.get("cold")):
            continue
        if last.get("route", route) != route or (reason == "budget" and backend != "gpu"):
            continue
        latest_ns = _elapsed_floor(last, reason)
        if latest_ns is None:
            continue
        # In short windows the percentile is the maximum. With one row
        # it must equal a supplied total, not just bound the known stages.
        p95 = reply.get("p95_total_ns")
        if p95 is not None and p95_index(slots) == slots - 1:
            if latest_ns > p95 or (slots == 1 and last.get("total_ns", p95) != p95):
                continue
        # A disabled router can still reuse a CPU answer. After stop even a
        # reused answer is marked stopped. One failed batch may span several rows.
        if "stopped" in reasons and reason != "stopped":
            continue
        if reason not in ("fault", "reused", "stopped"):
            if "fault" in reasons:
                continue
            if reason != "fallback" and ("fallback" in reasons or reply.get("fallbacks")):
                continue
        for op in reply.get("operations", ALL_OPS):
            if last.get("op", op) != op:
                continue
            candidate = backend != "native" and op in OPS
            if reason in _CANDIDATE_REASONS and not candidate:
                continue
            if (reason == "native-only" and candidate) or (reason == "shortcut" and op == "sum"):
                continue
            if _fits_remainder(reply, backend, slots - 1, op, reason, latest_ns):
                return True
    return False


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

    # Null last or null p95 establishes an empty window. Omission does not.
    last = reply.get("last")
    if ("last" in reply and last is None) or reply.get("p95_total_ns", 0) is None:
        if total:
            return False
        total = 0
    if "p95_total_ns" in reply and reply["p95_total_ns"] is not None:
        if not _unsigned(reply["p95_total_ns"]) or total == 0:
            return False

    if not all(_unsigned(reply.get(key, 0)) for key in ("verified", "fallbacks", "discarded", "vetoed")):
        return False
    if reply.get("discarded", 0) > reply.get("fallbacks", 0):
        return False
    if "vetoed" in reply and "reasons" in reply:
        if reply["vetoed"] != sum(reply["reasons"].get(k, 0) for k in ("idle", "pressure", "unobserved")):
            return False
    if "reasons" in reply:
        reasons = reply["reasons"]
        wins = sum(reasons.get(key, 0) for key in _VERIFIED_REASONS)
        if "verified" in reply and reply["verified"] != wins:
            return False
        if "fallbacks" in reply and reply["fallbacks"] != reasons.get("fallback", 0):
            return False
        if "budget" in reasons and backend != "gpu":
            return False
    # The first failed dispatch disables new attempts. All fallback rows
    # therefore come from at most one batch, even when counts are partial.
    if reply.get("fallbacks", reply.get("reasons", {}).get("fallback", 0)) > _MAX_BATCH:
        return False
    slots = total if total is not None else HISTORY_LIMIT
    if last is None:
        return _fits_remainder(reply, backend, slots)
    return type(last) is dict and _fits_last(reply, backend, slots, last)


def _valid_telemetry(reply, backend):
    # History is copied before the sensor snapshot. A fault or fallback
    # disables offload for the rest of this session; a stop need not be a fault.
    reasons = reply.get("reasons", {})
    last = reply.get("last") or {}
    faulted = (
        reply.get("fallbacks", 0) > 0 or "fallback" in reasons or "fault" in reasons
        or last.get("reason") in ("fallback", "fault") or "fallback" in last
    )
    failed = reply.get("failed", faulted)
    if type(failed) is not bool or (faulted and not failed):
        return False
    stopped = "stopped" in reasons or last.get("reason") == "stopped"
    temp, busy = reply.get("temperature_c"), reply.get("gpu_busy_pct")
    if failed or stopped or backend != "gpu":
        return temp is None and busy is None
    if temp is not None and not (type(temp) in (int, float) and 0 <= temp < GPU_TEMP_LIMIT):
        return False
    # Partial status is permitted, but an explicitly missing sample cannot
    # have a busy counter. Rounded remaining_s is not a freshness check.
    return busy is None or (
        _unsigned(busy) and busy <= 100 and ("temperature_c" not in reply or temp is not None)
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
        and _valid_telemetry(reply, backend)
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
