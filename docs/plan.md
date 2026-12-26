# GPU Bridge — proposed implementation plan

**Success means a real workload gets faster or consumes less host memory without losing correctness.** GPU utilization is not a goal. Use separately approved, isolated environments for all experiments.

## Decisions and ordered milestones

1. **Define the workload.** Start with exact comparisons of generated RGBA screenshot batches against one reference. Count differing pixels, include alpha; reject unequal dimensions. Compare optimized CPU streaming, GPU per image, GPU with resident reference and recompute without caching. First establish that this operation accounts for a meaningful share of batch time. If not, select another operation before writing a scheduler.
2. **Prove policy offline.** Use fake devices on an independent CPU runner. Model cold start, stale counters, missing thermal data, device loss, contention and cancellation. Never submit work without a supported device, fresh readings and an owner-approved safety envelope. Unknown inputs select CPU. Exit when every decision has a reason and repeated failures cannot loop.
3. **Qualify one disposable GPU lab.** No shared host, production storage, credentials or privileged access. Match the OpenCL device to its PCI identity and reject software renderers. Record driver, runtime, warnings, available memory, temperature and external watchdog. Resolve driver warnings before qualification. Start at 16 MiB with a single worker, not gigabytes. Stop on thermal limits, stale telemetry, allocation errors, mismatch or driver faults. Never induce a physical reset.
4. **Evaluate a volatile object cache.** Provide put/get/evict with owner, byte length, generation and expiry. Only accept reconstructible inputs. Reserve bytes atomically before allocation, release on cancellation, count staging and output buffers, evict unleased entries first. Never use a device allocation as the only copy of important data. Compare with a bounded CPU cache and normal file reads. Reject the cache if copies merely move or increase pressure.
5. **Route only proven cases.** Key observations by operation, size range, reuse, device and driver. Estimate queue + setup + transfers + execution + validation. Prefer CPU until a measured advantage survives full-batch comparison. Invalidate learned choices after runtime changes. Evaluate StarPU before building custom scheduling. No service or integration until separately reviewed.

## Failure and rollback contract

A parent process owns the deadline and retains a regeneration recipe. A short-lived unprivileged worker owns GPU resources. No arbitrary user kernels or shell input. A failed job returns no partial output. On timeout or invalid result invalidate the worker generation, reject late responses, disable GPU dispatch and retry once on CPU only for idempotent work within budget. Otherwise return an explicit failure. A driver hang may outlive a worker; quarantine the lab instead of resetting hardware. Rollback is selecting the original CPU implementation, with no host state to restore.

## Proposed acceptance criteria, not measured results

- Run at least 30 paired batches per case in each of three independent lab sessions; alternate order. Separate cold from warm runs. Measure full wall time including queue, copies, decoding and cleanup, p50/p95, CPU time, peak group memory, memory pressure, VRAM, temperature, errors and energy when available.
- Require exact output on every comparison, no resets or OOM events, no leaks following cancellation, and successful simulated device-loss recovery. No automatic retry after a failed CPU fallback.
- The [pixel comparison estimate](validation.md) only decides whether to investigate a workload. The [one-shot supervisor](../README.md#trusted-one-shot-supervisor) screens individual search cases for an approved lab. Neither qualifies an application.
- For latency claims, use the [offline application screen](qualification.md) against the strongest comparable CPU baseline. Require more than 20% lower median wall time, a strict majority of paired wins above the same threshold in each execution order, no p95 regression and lower total process CPU time in every cold and warm phase. Keep negative results in the evidence record. Peak host memory remains a separate research goal, not an exception to this screen.
- Keep anonymous fixtures, raw timings, versions, revision, thresholds and rejected cases in a reviewed evidence record. A separate owner decision is required for any deployment or integration.
