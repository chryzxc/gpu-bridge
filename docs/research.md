# Build or adopt? Evidence and trade-offs

**Decision:** reuse the compute stack. Design a small policy layer only if a representative workload benefits. Do not build a block driver or turn VRAM into swap. This is a review of upstream documentation, not a compatibility certification or an exhaustive market survey.

## What would qualify as a complete solution?

We need an unprivileged Linux application that keeps only replaceable data on the device, can choose CPU per operation based on full costs, and can recover from losing all GPU state. We also need evidence of lower host pressure or faster work at identical output. None of the reviewed candidates documents that whole combination. Lack of evidence is not evidence of a defect.

| Project | Advantage | Gap for our requirements | Decision |
|---|---|---|---|
| vswap [1] | Presents GPU storage as swap without modifying individual applications. | A GPU reset can destroy live pages; suspend is restricted. Rebuilding a cache cannot restore an arbitrary process. | Exclude. No kernel modules or system swap. |
| vramblk [2] | Reuses OpenCL and offers NBD or ublk interfaces. | Adds device setup, locked-memory constraints and data transfers. A block interface cannot decide which objects are safe to regenerate. | Study allocation, avoid block layer. |
| vramfs [3] | FUSE lets existing file-oriented programs use VRAM. | Mount lifecycle, copies and volatile files; upstream warns about instability at high allocations. | Reference only; do not copy source without confirming permission. |
| StarPU [4] | Schedules explicit implementations and manages transfers. | Needs task implementations and application integration. It cannot supply the application-specific implementation. | Reconsider before writing a multi-device scheduler. |
| XSched [11] | Schedules competing accelerator workloads. | Prioritizing GPU work does not establish that a CPU task should move there or how to rebuild a lost object. | Defer until contention is measured. |
| c0deJedi/nbd-vram [12] | Targets memory-constrained Linux systems. | Swap semantics cannot distinguish disposable data from live process state. | Reference only. |

## What we actually use

The exploratory script uses PyOpenCL [7] for device operations and NumPy [8] for deterministic inputs and a CPU reference. Mesa Rusticl is an external OpenCL implementation; its documentation cautions about stability when enabling drivers.[6] Runtime availability alone does not demonstrate compatibility.

The Linux memory controller can invoke an OOM kill within a constrained group.[5] Moving an independent cache onto a GPU does not raise that limit.

## Costs of building our own layer

**Benefits:** per-operation decisions, explicit ownership, no mounts, bounded allocations, a CPU reference, and the ability to reject slow paths. **Costs:** adapters per workload, extra copies, device-specific behavior, power, thermal load and maintenance. Keeping original bytes in RAM alongside a device copy may increase peak memory. Compare against simply dropping the cache, recomputing, using normal filesystem caching and retaining data on CPU.

## Review provenance

GitHub metadata at review: vswap `1e74dd5` (GPL-2.0), vramblk `83bdc81` (AGPL-3.0), vramfs `cc2605e` (no license identified by GitHub). These are research references, not vendored components. Before adopting anything, pin the exact revision, check the actual license files and record notices. No project license or redistribution decision has been made.

## Sources

[1] https://github.com/aedalzotto/vswap
[2] https://github.com/theblazehen/vramblk
[3] https://github.com/Overv/vramfs
[4] https://starpu.gitlabpages.inria.fr/features.html
[5] https://docs.kernel.org/admin-guide/cgroup-v2.html
[6] https://docs.mesa3d.org/rusticl.html
[7] https://github.com/inducer/pyopencl
[8] https://github.com/numpy/numpy
[11] https://github.com/XpuOS/xsched
[12] https://github.com/c0deJedi/nbd-vram
