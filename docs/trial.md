# Isolated trial checklist

This is a test candidate, not a production scheduler or a system memory extension. No compatibility claims. Do not enable physical acceleration on the basis of CPU emulation.

## Repeatable CPU rehearsal

Use the existing manual hosted-only CPU workflow on the exact candidate revision. Require a successful full run, no skips, actual kernel launches, a matching independent oracle, and cleanup after faults. `gpu_bridge.compute.candidate.execute` defaults to native search. Only controlled experiments should force a trial. It checks results against native search, so the guarded path incurs verification overhead. `Profile` is caller-supplied; use only paired samples for the same environment and workload. Never promote a profile from emulation to hardware.

`gpu_bridge.compute.candidate.trial()` uses separate CPU processes per path and one deterministic 1 MiB corpus, 20 batches of eight patterns per path. Report process peak RSS, setup and total in-worker time including cleanup, nearest-rank p95 and median per batch. Fresh uploads and already-resident data share one compiled program within each path. Transfer counters cover measured batches (not priming); they describe logical copies, not PCIe traffic. Timings exclude process launch, IPC and the parent oracle check. These are screening metrics, not release gates.

`Batch.many` groups up to four block results in a single readback when
its buffer budget permits. Each launch writes a separate row. The worker
waits before reusing or evicting source buffers and copies only filled rows,
including the final partial group. Each row is checked separately. This
reduces copy calls, not result bytes or kernel launches. Extra output rows
can displace cached sources. Compare upload counts and end-to-end time
before treating fewer transfers as a gain. Native routing is unchanged.

## Before any physical trial

1. Obtain separate approval for an expendable isolated machine (or the limited local check below), exact device binding, maximum temperature, minimum spare memory, maximum telemetry age, maximum runtime and watchdog. Refuse missing or ambiguous inputs. Never use production data or system swap.
2. Rehearse against the CPU runtime with synthetic telemetry. Use one worker, one immutable source and a small batch. Reject stale readings, missing identity, thermal limits, deadline expiry or a broken watchdog. The guard is cooperative; only an external supervisor can interrupt a hung driver call.
3. On a separately approved machine only, bind the lab adapter to one verified device and an independent telemetry feed. Require matching device identity throughout. Keep a second observer outside the worker. Never infer identity from a marketing name or the first enumerated device. Do not proceed if these preconditions cannot be verified.
4. Record cold and warm comparisons with an optimized native reference. Count errors, retries and timeouts. Include queue, initialization, validation and teardown in the end-to-end measurement. Re-run in alternate order over independent sessions. Follow the thresholds in plan.md; a negative result means keep native routing.
5. Stop immediately on mismatch, allocation failure, deadline, cancellation, pressure, warnings or lost telemetry. Terminate and reap the child, discard all experimental outputs, close the queue and buffers, and re-read the original input only if budget remains. Never reset a device. If the process cannot be reaped, isolate the lab machine and stop. End the trial by removing the disposable workspace; no persistent services or driver settings are required.

## Controlled local check

With explicit owner approval on a nonproduction Linux development host, first run only the synthetic guard tests that use no OpenCL runtime. For a physical check, require separate GPU approval, verified backups, a recovery plan, no competing critical jobs and a warning-free runtime. Stop if any condition is unknown. Use a temporary workspace without elevated privileges or persistent changes.

Allow one `gpu_bridge.devices.lab_linux.run` call with synthetic data, one worker, at most 16 MiB of application buffers, at least 2 GiB of spare device memory, samples no older than 0.5 seconds, a 65 °C cutoff and an external five-second deadline. Keep the internal deadline shorter. A watchdog cannot guarantee recovery from a kernel hang. Complete step 2 on an approved isolated CPU runner before the local check. Apply steps 3 and 5 to the local check. No retries, benchmarks, stress tests or routing changes. Step 4 and hardware qualification still require a disposable lab.

## Linux adapter (unqualified)

`gpu_bridge.devices.lab_linux.run(data, keys, limits=policy, approved=True)` requires a separately authorized disposable lab or the controlled local check above. Call from a guarded Python entry point with synthetic bytes (1 byte–1 MiB), a tuple of patterns and a `gpu_bridge.devices.lab_guard.Limits` policy. The flag records consent; it does not grant it. The adapter rejects policies outside these limits before opening a telemetry provider: a 32 KiB–16 MiB application buffer budget, at least 2 GiB in reserve, a temperature cutoff no higher than 65 °C, a maximum reading age of 0.5 seconds and an internal duration strictly below five seconds. Use stricter limits as needed. Calling `gpu_bridge.compute.candidate.lab_trial` with a trusted adapter directly enforces the same input and policy bounds. The separately qualified `gpu_bridge.api.workloads.route` path caps the trial at 3.8 seconds. A trusted system OpenCL ICD loader shared with PyOpenCL is required. Never use an untrusted driver or mix loaders.

One monotonic deadline covers provider lookup, sampling, launch, worker supervision and native verification. A trusted caller can supply an earlier absolute `deadline` in monotonic seconds; a later one cannot extend the duration. If the initial monitor is unavailable, native fallback has only the time left. Setup does not start a new clock.

`gpu_bridge.devices.lab_linux.run`, `gpu_bridge.devices.lab_linux.run_batches` and `gpu_bridge.devices.warm_lab.run` require the reserve **plus** the full buffer budget at admission and again just before starting the child. While the worker may hold those buffers, checks require the reserve alone. The parent checks cancellation and time after the last prelaunch reading. A child that observes an expired cutoff or a stale prelaunch sample on entry skips the worker. It checks the age of the sample captured at launch, even if the parent has since received newer readings. These are cooperative checks, not a memory reservation or a guarantee that startup or cleanup will finish in time. Keep the external watchdog.

The adapter requires one available discrete GPU matching the PCI vendor and canonical address using [Khronos PCI bus information](https://github.com/KhronosGroup/OpenCL-Headers/blob/main/CL/cl_ext.h), valid memory and temperature readings on that same device. No hotplug. Sensor timestamps describe reads, not hardware refresh. Require an external supervisor because sensor reads, process startup and driver calls can stall. Treat exceptions and `retry` as failed trials. `verified` requires both matching counts and a clean worker exit before the cutoff. A failed search-buffer release invalidates the trial even when the counts match. A result sent before a shutdown failure is discarded. Monitoring continues through worker exit. Verification does not imply a speedup. Hosted tests use mocked bindings and temporary sensor fixtures, never a physical GPU.

CPU routing accepts only in-process profiles with backend `pocl-cpu-v1`, matching `workload_id(data, keys)` and monotonic `measured` time within 60 seconds. Discard on any runtime change. Worker RSS is Linux VmHWM in KiB, or unavailable, not VRAM or incremental allocation.

## Telemetry providers

`gpu_bridge.devices.telemetry.resolve` matches the PCI vendor for the approved slot against a fixed registry. It never imports a plugin by name from a device, environment variable or configuration file. No hardware is accessed on import. The read-only probe enumerates graphics and accelerator classes; a trial always requires an explicit slot and independently supplied limits. The OpenCL worker rejects reported unified memory, missing PCI information, mismatches and ambiguous devices before creating a context.

The built-in readers are experimental interfaces, not compatibility claims:

- The sysfs reader uses `mem_info_vram_total`, `mem_info_vram_used` and the hottest readable hwmon input in millidegrees. A memory-only snapshot cannot authorize a trial.
- The [Sysman reader](intel.md) requires one discrete root device with a single local memory domain.
- The NVML reader needs a trusted system NVML library and the optional [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/) binding (`pynvml`). It checks the returned PCI address, reads total and free bytes and converts the GPU temperature from Celsius. This is not a hotspot measurement. Set limits for that sensor. Initialization and shutdown occur on each sample; account for that cost when setting the watchdog. No drivers or Python packages are installed automatically.

To extend monitoring, pass a tuple of trusted `Provider(pci_vendor_id, reader)` entries as `providers=` to `gpu_bridge.devices.lab_linux.run`. The reader receives the PCI device directory and returns `Reading(slot, total_bytes, free_bytes, millidegrees)` from that same device. A trusted reader must check its own hardware identity, freshness and units. It runs in the supervisor, not a sandbox. No shared-memory estimate or model-name match is acceptable. The tests exercise a custom vendor with synthetic readings only.

Missing or ambiguous providers and unavailable initial readings select native counts within the remaining budget. After admission, loss of monitoring aborts the trial. Do not switch devices, relax limits or retry a failed trial automatically. The normal CPU path requires no provider. Revert to that path by omitting lab calls.
