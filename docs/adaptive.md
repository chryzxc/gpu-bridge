# Adaptive lab routing

This is an experimental operation router, not a transparent process migrator. Follow the [isolated trial checklist](trial.md). Use only synthetic data. Nothing here starts a service, changes a driver or authorizes an experiment.

## Find opportunities without moving work

`discover --approved-lab --watch --learn` emits one anonymous observation per window until interrupted. Omit `--learn` for stateless scans. Recurring CPU use is a profiling lead, not a GPU decision. No scanner sends process data to a worker.

For actual operation decisions, pass JSON lines to `adaptive`. Any language can keep the pipes open. Answers are flushed to stdout and completion events to stderr. Use a private directory and drain both streams; a slow observer can block the caller. In an approved isolated lab:

```sh
umask 077
printf '%s\n' '{"data":"0102"}' '{"data":"616261","keys":["61"]}' | ./gpu-bridge adaptive 2>events.jsonl
./gpu-bridge operation-report <events.jsonl
```

Each input follows the `run` wire format. With `op` omitted, `keys` selects overlapping literal search, `other` selects packed RGBA difference, `dims` selects nearest-neighbor resize and plain bytes select byte sum. Ambiguous combinations fail. Supply an explicit operation for compression or decompression (CPU only). Close stdin after at most 256 frames. Invalid input stops the stream; discard incomplete output on error. For raw input use `adaptive --logs PATTERN ...` (96 KiB chunks plus overlap), or `adaptive --compare BEFORE AFTER` for PNG files (Pillow required). These adapters return one final answer and emit events per submitted chunk, not per internal helper call.

A cooperating Python module can capture ordinary unqualified `sum(bytes)` calls without patching global builtins or checking program names:

```python
import sys
from gpu_bridge.routing.adaptive import Adaptive

if __name__ == '__main__':
    with Adaptive(events=sys.stderr) as runtime, runtime.capture(globals()):
        print(sum(b'ab' * 40000))
```

Use a single owning thread and a trusted ordinary module with no `sum` override. Other threads, imported modules, cached aliases, subclasses, non-integer starts, empty or over-1-MiB buffers and non-bytes inputs keep native behavior without telemetry. The module binding is temporary. For explicit jobs use `runtime.apply(Job(...))`. Protect process startup with a main guard.

## Qualification is local to one runtime

* Default `native` is shadow mode: `candidate` means eligible by operation and size, not faster. Small inputs (under 64 KiB), shortcuts and unsupported jobs stay local.
* `--backend pocl --approved-lab` uses the CPU OpenCL worker for rehearsal only. `--backend gpu --device PCI_ADDRESS --approved-lab` requires separate physical approval, exact binding and an external five-second watchdog around the entire trial. Existing worker limits still apply, including four seconds from runtime construction for the GPU, 16 dispatches and 1 MiB cumulative logical bytes. Prepare input first. Some shapes cannot qualify within that budget. No automatic budget reset or promotion across devices. Python equivalents are `backend`, `device`, `approved=True`.
* Without `--promote` (Python `promote=True` to opt in), every candidate answer is checked against CPU and the CPU result is returned. Cold startup does not train. Three warm matches must each take less than 80% of their CPU reference time, including worker IPC and validation. Buckets use operation, exact primary size, image dimensions and pattern lengths, not contents. Up to 256 shapes and five recent pairs per shape are kept in memory.
* **Only for disposable experiments:** promotion returns up to three consecutive device answers without computing CPU references, then rechecks. This can silently return a wrong but well-shaped answer. A later mismatch cannot repair earlier results. Do not use for production or consequential outputs. A slow direct result is returned but demotes the shape. Mismatch, malformed result or worker failure disables further attempts and returns native results. Budget exhaustion or expiry keeps remaining work on CPU. No timing history is persisted.

## Reading the evidence

`session --events` and an explicitly configured CPU service with `GPU_BRIDGE_EVENTS=1` emit JSON lines on stderr for completed router jobs, even without client receipts. This does not change the shared protocol. Existing sessions **always** return CPU references; checked device work is not a direct offload. Rejected frames, cancelled futures, client-local fallbacks and unrelated applications are outside this stream. Service events can be retained in the user journal; configure restricted retention separately. No input bytes, patterns, results, paths, source labels or exception messages are included. Sizes and timing are still sensitive.

Use `operation-report` on one trusted stream per runtime. Counts distinguish `route` (answer source), `backend` (configured experiment), `checked` (successful reference comparison), and `reason`. Only direct `gpu` answers count as physical offloads; `pocl` is CPU. Session batch time repeats across peers; do not sum it. `total_ns` excludes event output and outer application I/O. `at_ns` is wall time. Sequence gaps or resets flag incomplete/mixed streams; a missing tail cannot be inferred. The report is not authentication or proof of speedup. Compare complete application runs on identical inputs before claiming savings. No data means unknown workload coverage.

## Pressure and memory experiments

In an approved isolated lab, pass `observe=callback` to `Adaptive`. Return a dict with
`at` (monotonic seconds), `cpu` and `gpu` (busy percentages), `ram` (available
percentage), `free` (free device bytes), and `opportunities` from discovery.
Supply fresh counters, not a cached timestamp refreshed after the fact. Unknown,
stale or pressured readings veto dispatch. Below 50% CPU, recurring high-confidence
user CPU activity can justify calibration, never promotion by itself. For an approved GPU stream, omitting the callback now reads Linux CPU deltas,
available memory, and the selected device's temperature, headroom and busy counter.
The first dispatch is checked again after startup. A missing busy counter or an
unusable reading keeps the operation on CPU. Without discovery history the default
requires at least 50% CPU activity. PoCL and native modes do not open device counters. `paired_delta_ns` compares native
wall time with dispatch, not CPU saved; calibration performs both operations.

`gpu_bridge.memory.pages.Pages(pool, file)` borrows a pool and duplicates the
file descriptor. Use a flushed, immutable regular file and one owner. Within the
context call `read(offset, length)` for up to 1 MiB. Changes detected by file
metadata or recovery digest checks raise an error. Close the pool separately to
release retained buffers. This does not add system RAM or ensure dedicated residency.

`assess --memory` extends the offline qualification format. Every pair must also
include `native_rss`, `routed_rss` (positive peak resident bytes across equivalent
process scopes), `dedicated` (positive verified dedicated bytes for this workload),
and `recovered: true` after a successful recovery check. RSS must fall on every pair.
Supply independently collected evidence; the command cannot authenticate provenance
or grant device access. CPU emulation is not physical qualification.
