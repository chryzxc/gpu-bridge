# Application routing experiment

There is no system switch, daemon or transparent Linux offload. Applications supply immutable bytes and patterns to a single-owner `Bridge`. `cache` keeps a bounded host copy, not a reservation of GPU memory. Keep an authoritative original elsewhere. Insertion evicts least-recently-used entries to fit the byte limit and 1,024 names. Evicted names raise `KeyError`. `search` returns overlapping match counts in pattern order; `route` describes the last successful call.

## Measuring a cold route

In the isolated hosted CPU lab only, under a guarded main entry point with just the PoCL CPU ICD visible, create `Bridge(cpu_lab=True)`. Cache a synthetic byte string and call `calibrate(name, patterns)` in three separate rounds. A round defaults to 30 paired searches in alternating order. Each comparison measures milliseconds for a complete native call and a verified spawned CPU OpenCL call, including process setup, transfers, computation, native verification and teardown. Calibration is explicit, potentially expensive and cancellable between operations. A short round is diagnostic only. Do not transfer results to warm, persistent or physical GPU workloads.

Three qualifying rounds for the exact bytes and ordered patterns must fit within 60 seconds from the first completed round. Each needs at least 15% lower median with at most 5% worse nearest-rank p95. This is a conservative screening rule, not independent hardware qualification. With full CPU verification included the trial is likely slower; negative results are expected. Search also needs caller-supplied fresh `psi` (memory pressure below 10 percent) and `age` (0–2 seconds). Missing inputs select native. A failed worker invalidates the history. Discard the instance whenever the runtime changes. No measurements are persisted.

## Device inventory

Only on a separately authorized disposable machine, `inventory.enumerate_gpus(approved=True)` opens the OpenCL runtime for discovery, not a compute context. It lists available GPU entries exposing the PCI identity extension. `recommend(rows, allowed_slots, budget)` excludes duplicate slots, shared or unknown memory, missing providers and insufficient allocation capacity. It ranks remaining entries by total memory, then PCI address. Static capacity is not live headroom or evidence of performance. A recommendation never authorizes execution. A separately approved `lab_linux.run` still checks the exact slot, live measurements and safety limits. No physical GPU is enabled by the application scheduler.
