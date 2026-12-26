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
