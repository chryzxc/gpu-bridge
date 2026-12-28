# Assessing an application offline

`./gpu-bridge assess < measurements.json` reads one UTF-8 JSON object from standard input (maximum 4 MiB). It does not start a worker, open a device, change routing or approve a deployment. Use previously collected, independently reviewed measurements. Do not collect new samples on a development or production host.

**Compare the whole application.** Pair the same input and output contract against the strongest native implementation. Include startup, input preparation, queueing, transfers, CPU verification, result decoding and cleanup where applicable. Measure process CPU time across all participating processes, including the worker, without counting the same interval twice. Never sum a batch cost once per client. A receipt's `cpu_ns` is elapsed time for native work, **not** this CPU measurement. A receipt's `total_ns` excludes client costs. Neither a receipt nor kernel timings alone are evidence for this command.

## Input contract

One report covers one workload, size range, reuse pattern, runtime and device configuration. Keep identifying details and raw data private. The object has only `sessions`, an array of 3–100 independent sessions. Each session has exactly these fields:

- `id`: distinct nonblank string after trimming. Use anonymous labels.
- `safe`: `true` only after independent review of the [safety and recovery criteria](plan.md). Include failed trials; never remove a failure to pass the screen.
- `cold` and `warm`: separate arrays of 30–10,000 paired observations each. The overall CLI size limit still applies. Measure startup in each cold observation; do not copy warm rows into cold runs.

Each observation contains exactly these seven fields:

| Field | Meaning |
| --- | --- |
| `order` | Integer 0 (native first) or 1 (routed first). Alternate starting with 0 in each phase. |
| `native_ns`, `total_ns` | End-to-end wall time of native and routed application runs respectively. |
| `baseline_cpu_ns`, `cpu_ns` | Process CPU time for the native and routed applications respectively. |
| `verified` | Boolean: full output matched the independent reference. |
| `physical` | Boolean: confirmed physical GPU execution, not a requested backend, simulation, CPU OpenCL or fallback. |

All times must be positive integer nanoseconds below 2^63. All three boolean indicators (`safe`, `verified`, `physical`) must be literal `true` to pass. The screen cannot verify provenance, independence or truthful labels. It rejects unknown fields. `gpu_bridge.routing.warm_report.assess(rows)` also accepts an entire phase without `order` for exploration only; use `review(sessions)` or `release_gate(sessions)` for the full decision.

## Reading the decision

Every session must pass **both** phases independently. Each phase needs:

- More than 20% lower median wall time, no increase in nearest-rank p95 wall time, and lower total process CPU time.
- More than 20% lower wall time on a strict majority of matched pairs (`wins`), both overall and separately in each execution order. A pooled median can otherwise conceal an advantage confined to whichever implementation ran second.

Exit 0 means the offline screen passed. Exit 1 means the evidence did not qualify. Both return JSON with `eligible`, `reasons` and `sessions` in input order, without labels or raw observations. Inspect each failing phase for `median`, `p95`, `cpu-time`, `paired-wins`, or `order-bias` (insufficient wins in at least one order, not a diagnosis of the cause). `speedup` is the ratio of wall-time medians and `cpu_saved` is the fraction of baseline CPU time avoided. Only the decision uses exact integer comparisons; displayed ratios may round.

Exit 2 means the CLI could not read the report. Check the size limit, JSON syntax, duplicate keys and top-level field. Unquoted `NaN`, `Infinity` and `-Infinity` are not valid JSON. The reader also rejects exponents such as `1e999` that overflow to infinity. The CLI prints no report on this path.

A pass is a reason to review the original evidence, not permission to bypass verification, extend a session, install a service or enable a route.
