"""Offline screening of paired measurements. Never grants device access."""

FIELDS = ("native_ns", "total_ns", "cpu_ns", "baseline_cpu_ns")
REQUIRED = frozenset((*FIELDS, "physical", "verified"))
ORDERED = REQUIRED | {"order"}


def _twice_median(values):
    # Products near the strict 80% boundary must not round through floats.
    n = len(values)
    return values[(n - 1) // 2] + values[n // 2]


def _win(row):
    return row["total_ns"] * 5 < row["native_ns"] * 4


def assess(rows, *, require_order=False):
    """Assess one phase. Unordered rows are only for exploratory summaries."""
    n = len(rows) if type(rows) in (tuple, list) else 0

    def reject(reason):
        return {"eligible": False, "samples": n, "reasons": [reason]}

    if not 30 <= n <= 10000:
        return reject("sample-count")
    ordered = require_order or any(type(r) is dict and "order" in r for r in rows)
    keys = ORDERED if ordered else REQUIRED
    for i, row in enumerate(rows):
        if type(row) is not dict or row.keys() != keys:
            return reject("fields")
        if row["verified"] is not True or row["physical"] is not True:
            return reject("unverified-or-nonphysical")
        if any(type(row[k]) is not int or not 0 < row[k] < 2**63 for k in FIELDS):
            return reject("timing")
        if ordered and (type(row["order"]) is not int or row["order"] != i % 2):
            return reject("order")

    native = sorted(r["native_ns"] for r in rows)
    routed = sorted(r["total_ns"] for r in rows)
    cpu = sum(r["cpu_ns"] for r in rows)
    baseline = sum(r["baseline_cpu_ns"] for r in rows)
    mid_native, mid_routed = _twice_median(native), _twice_median(routed)
    p = (95 * n - 1) // 100
    wins = sum(map(_win, rows))
    reasons = []
    if mid_routed * 5 >= mid_native * 4:
        reasons.append("median")
    if routed[p] > native[p]:
        reasons.append("p95")
    if cpu >= baseline:
        reasons.append("cpu-time")
    if wins * 2 <= n:
        reasons.append("paired-wins")
    if ordered:
        for subset in (rows[::2], rows[1::2]):
            if sum(map(_win, subset)) * 2 <= len(subset):
                reasons.append("order-bias")
                break
    return {
        "samples": n,
        "eligible": not reasons,
        "reasons": reasons,
        "wins": wins,
        "speedup": mid_native / mid_routed,
        "cpu_saved": (baseline - cpu) / baseline,
        "native_p95_ns": native[p],
        "routed_p95_ns": routed[p],
    }


def review(sessions):
    """Screen one trusted case. Never return input labels or raw samples."""
    if type(sessions) not in (tuple, list) or not 3 <= len(sessions) <= 100:
        return {"eligible": False, "reasons": ["session-count"], "sessions": []}
    seen = set()
    reports = []
    for session in sessions:
        if type(session) is not dict or session.keys() != {"id", "safe", "cold", "warm"}:
            reports.append({"eligible": False, "reasons": ["session-fields"]})
            continue
        name = session["id"]
        reasons = []
        if type(name) is not str or not name.strip() or name.strip() in seen:
            reasons.append("session-id")
        else:
            seen.add(name.strip())
        if session["safe"] is not True:
            reasons.append("safety")
        phases = {k: assess(session[k], require_order=True) for k in ("cold", "warm")}
        reasons.extend(k for k, phase in phases.items() if not phase["eligible"])
        reports.append({"eligible": not reasons, "reasons": reasons, **phases})
    passed = all(r["eligible"] for r in reports)
    return {"eligible": passed, "reasons": [] if passed else ["session"], "sessions": reports}


def release_gate(sessions):
    return review(sessions)["eligible"]


def review_memory(sessions):
    """Require recovery, dedicated residency and lower RSS on every timed pair."""
    reject = {'eligible': False, 'reasons': ['memory-evidence'], 'sessions': []}
    if type(sessions) not in (list, tuple) or not 3 <= len(sessions) <= 100:
        return reject
    extra = {'native_rss', 'routed_rss', 'dedicated', 'recovered'}
    clean = []
    for session in sessions:
        if type(session) is not dict:
            return reject
        stripped = session.copy()
        for phase in ('cold', 'warm'):
            rows = session.get(phase)
            if type(rows) not in (list, tuple) or not 30 <= len(rows) <= 10000:
                return reject
            stripped[phase] = []
            for row in rows:
                if (type(row) is not dict or row.keys() != ORDERED | extra
                        or row['recovered'] is not True
                        or any(type(row[k]) is not int or not 0 < row[k] < 2**63
                               for k in ('native_rss', 'routed_rss', 'dedicated'))
                        or row['routed_rss'] >= row['native_rss']):
                    return reject
                stripped[phase].append({k: row[k] for k in ORDERED})
        clean.append(stripped)
    return review(clean)


def read_report(stream, *, memory=False):
    from gpu_bridge.routing.warm_io import decode_request

    limit = 4 << 20
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("report size")
    request = decode_request(data.decode("utf-8"))
    if request.keys() != {"sessions"}:
        raise ValueError("expected sessions")
    return (review_memory if memory else review)(request["sessions"])
