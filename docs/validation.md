# First workload: compare a batch against one reference

**Design only.** [Host restrictions](../AGENTS.md) take precedence. This is a candidate for reusing one GPU buffer.

## Decision before implementation

What fraction of a representative batch is spent comparing pixels, rather than launching the browser, waiting for network responses, decoding images or writing results? Use only synthetic inputs on an approved independent runner. Record the stages separately and keep their sum consistent with elapsed time; report overlap explicitly. Do not upload private screenshots or traces.

If removing the comparison entirely would save less than 15% of elapsed time and the replaceable buffers cannot account for 20% of peak host memory, stop here. These are feasibility cutoffs, not acceptance criteria. Clearing one only justifies further investigation; latency claims must meet the stricter [whole-application screen](qualification.md). If the data is inconclusive, record that rather than assuming the GPU helps. Synthetic gains alone cannot justify integration.

## Exact result contract

One reference and an ordered, nonempty batch of candidates. Each image has positive integer width and height and exactly `width × height × 4` bytes of tightly packed, row-major, straight-alpha RGBA8. Check overflow, dimensions, batch bounds and lengths before allocation. No tolerance, rescaling, premultiplication or color conversion. Count a pixel once if any channel differs, including hidden RGB at zero alpha. Return one integer per candidate in input order. Reject an invalid batch as a whole.

| Case | Expected result |
|---|---|
| Identical 1×1 images | Zero |
| Only alpha differs; only hidden RGB differs; all channels differ at one pixel | One in each case |
| 3×2 image with changes at the last pixel of row one and first of row two | Two |
| 257×129 image with only the last pixel changed | One; do not drop the partial final tile |
| Batch of identical, entirely changed, identical images | Zero, width × height, zero |
| Same byte count but different shape; truncated or trailing bytes; empty batch; impossible dimensions | Reject before dispatch; no partial result |

Use an independent scalar reference for correctness and an optimized streaming CPU implementation for timing. Do not time the scalar oracle as the competitor. Generate repeatable cases with a versioned generator, fixed seed and recorded mutation positions.

## Ordered work and exit criteria

- [ ] **A — CPU only, separate approval.** Establish the contract above. Compare streamed reads, bounded CPU reuse and regeneration. Measure batches of 1, 8 and 32 candidates at 256×256 and 1280×720. Stream candidates rather than preloading them. Record a stop or proceed decision using the upper bound above.
- [ ] **B — simulated failures, no GPU access.** Use a fake clock and fake device. Missing or stale telemetry, unknown identity, insufficient space or a missing safety limit must select CPU without opening a device. Cancellation releases reservations and returns no result. A late completion cannot overwrite a newer result. Device loss invalidates all leases. A deadline that has already expired permits no retry. Verify one CPU retry at most and no dispatch after quarantine.
- [ ] **C — separate disposable GPU lab only, after A and B.** Require explicit owner approval of machine, thermal ceiling, sampling age, worker deadline and watchdog. Start with the smallest case, one worker and a 16 MiB ceiling on live application device allocations. Reserve reference, one candidate, scratch, output and device staging together before submission. Record runtime overhead separately. Skip cases that cannot fit. Stop on warnings, stale readings, mismatch, allocation failure or driver fault. Do not reset the device.
- [ ] **D — compare complete paths on the same lab machine.** Repeat the CPU baselines there. Compare uploading both images each time against keeping the reference resident. Include the first upload, synchronization, validation and cleanup. Do not compare timings from different hosts. Report cold and warm separately. Cache invalidation must force a fresh upload. No production routing, even after a pass.

## Evidence required for a decision

Use the [paired-session protocol](plan.md#proposed-acceptance-criteria-not-measured-results). For each session, case and path retain the revision, generator version, seed, runtime versions, anonymous hardware class, order, pair ID, wall time, CPU time, peak host memory for the whole worker group, device bytes, correctness status, failure reason and fallback count. Mark unavailable measurements as missing, never zero. Count timeouts and failed pairs; do not silently discard them.

Compare median elapsed time to the fastest valid CPU median and median per-batch peak host memory to the lowest valid CPU median peak. Compare p95 elapsed time with the fastest CPU path by median. Require the same benefit criterion across all sessions, plus the latency and safety gates in the plan. A missing required metric leaves that claim unproven. Record **reject**, **inconclusive**, or **candidate for review** per case, including negative results. No decision authorizes deployment.
