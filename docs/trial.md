# Isolated trial checklist

This is a test candidate, not a production scheduler or a system memory extension. No compatibility claims. Do not enable physical acceleration on the basis of CPU emulation.

## Repeatable CPU rehearsal

Use the existing manual hosted-only CPU workflow on the exact candidate revision. Require a successful full run, no skips, actual kernel launches, a matching independent oracle, and cleanup after faults. `candidate.execute` defaults to native search. Only controlled experiments should force a trial. It checks results against native search, so the guarded path incurs verification overhead. `Profile` is caller-supplied; use only paired samples for the same environment and workload. Never promote a profile from emulation to hardware.

`candidate.trial()` uses separate CPU processes per path and one deterministic 1 MiB corpus, 20 batches of eight patterns per path. Report process peak RSS, setup and total in-worker time including cleanup, nearest-rank p95 and median per batch. Fresh uploads and already-resident data share one compiled program within each path. Transfer counters cover measured batches (not priming); they describe logical copies, not PCIe traffic. Timings exclude process launch, IPC and the parent oracle check. These are screening metrics, not release gates.

## Before any physical trial

1. Obtain separate approval for an expendable isolated machine, exact device binding, maximum temperature, minimum spare memory, maximum telemetry age, maximum runtime and watchdog. Refuse missing or ambiguous inputs. Never use production data or system swap.
2. Rehearse against the CPU runtime with synthetic telemetry. Use one worker, one immutable source and a small batch. Reject stale readings, missing identity, thermal limits, deadline expiry or a broken watchdog. The guard is cooperative; only an external supervisor can interrupt a hung driver call.
3. On a separately approved machine only, bind the lab adapter to one verified device and an independent telemetry feed. Require matching device identity throughout. Keep a second observer outside the worker. Never infer identity from a marketing name or the first enumerated device. Do not proceed if these preconditions cannot be verified.
4. Record cold and warm comparisons with an optimized native reference. Count errors, retries and timeouts. Include queue, initialization, validation and teardown in the end-to-end measurement. Re-run in alternate order over independent sessions. Follow the thresholds in plan.md; a negative result means keep native routing.
5. Stop immediately on mismatch, allocation failure, deadline, cancellation, pressure, warnings or lost telemetry. Terminate and reap the child, discard all experimental outputs, close the queue and buffers, and re-read the original input only if budget remains. Never reset a device. If the process cannot be reaped, isolate the lab machine and stop. End the trial by removing the disposable workspace; no persistent services or driver settings are required.
