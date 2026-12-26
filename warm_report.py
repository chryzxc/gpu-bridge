"""Offline gate for independent paired measurements. Never grants device access."""

from statistics import median


def assess(rows):
    fields = ("native_ns", "total_ns", "cpu_ns", "baseline_cpu_ns")
    if not 30 <= len(rows) <= 10000 or not all(
        type(r) is dict
        and r.get("verified") is True
        and r.get("physical") is True
        and all(type(r.get(k)) is int and 0 < r[k] < 2**63 for k in fields)
        for r in rows
    ):
        return {"eligible": False, "samples": len(rows)}
    a, b, c, d = [sorted(r[k] for r in rows) for k in fields]
    p = (95 * len(rows) + 99) // 100 - 1
    return {
        "samples": len(rows),
        "eligible": median(b) * 5 < median(a) * 4 and b[p] <= a[p] and sum(c) < sum(d),
        "speedup": median(a) / median(b),
        "cpu_saved": 1 - sum(c) / sum(d),
        "native_p95_ns": a[p],
        "routed_p95_ns": b[p],
    }


def release_gate(sessions):
    """Screen a single trusted case; never change routing or device access."""
    if type(sessions) not in (tuple, list) or not 3 <= len(sessions) <= 100:
        return False
    seen = set()
    for session in sessions:
        if type(session) is not dict or session.get("safe") is not True:
            return False
        name = session.get("id")
        if type(name) is not str or not name.strip() or name.strip() in seen:
            return False
        seen.add(name.strip())
        for key in ("cold", "warm"):
            rows = session.get(key)
            if type(rows) not in (list, tuple) or not assess(rows)["eligible"]:
                return False
            for i, row in enumerate(rows):
                if type(row.get("order")) is not int or row["order"] != i % 2:
                    return False
    return True
