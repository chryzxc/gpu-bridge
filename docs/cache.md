# Volatile object cache

Use one `ObjectCache(device, budget, reserve=0)` per owner and worker. Keep the
original immutable bytes and fall back to them on every miss. Use small stable
hashable keys, never payloads as keys. There is no persistence or backing store.

- `put(key, data, *, free, ttl=60)` returns a positive generation local to this
  instance or `None`. A replacement retires the previous generation even on
  refusal. Non-`bytes` data raises `ValueError`; empty objects and nonpositive
  or nonfinite lifetimes are refused. TTL is monotonic seconds from admission.
- `get(key, *, generation=None)` returns immutable bytes only after checking
  length, SHA-256 and expiry. Pass the generation from a successful put to
  require that version. A miss returns `None`. Hits refresh LRU, not TTL.
- `evict(key)` reports whether an entry was removed. `clear()` releases all
  entries; call it in `finally`. Neither operation resets the generation counter
  or re-enables a disabled instance.

`budget` is a positive integer device payload limit up to 16 MiB, with at most
1024 entries. `used` includes pending uploads. Supply a fresh integer `free`
reading in bytes **after** existing allocations. Unknown or insufficient room
for the upload plus the nonnegative `reserve` clears the cache without retry;
never assume an eviction immediately restores free memory. Otherwise admission
reclaims expired entries before LRU eviction. Expiry is lazy. A lock serializes
operations through blocking copies, so no leased buffer can be evicted. Device
methods must not call back into the cache.

`gpu_bridge.memory.object_cache.PoCL()` extends the existing CPU-only `gpu_bridge.compute.resident.PoCL` using the
same pinned PyOpenCL dependency. Upload copies the source at buffer creation;
download uses a blocking copy. There is no device scratch allocation. Separately
allow up to twice the object length on the host for readback staging and output,
plus caller-owned originals, retained results, metadata and runtime overhead.
This is not a bound on process memory or a claim of acceleration.

A backend must return an owned buffer from `upload(data)` or clean up before
raising, and return bytes from `download(buf, size)`. A transfer error, invalid
readback or failed `buf.release()` permanently sets `disabled` and triggers
best-effort cleanup of all entries. Zero logical usage cannot prove a failed
driver freed memory. Discard the worker on loss; enforce deadlines externally.
Only run synthetic tests on explicitly approved isolated CPU runners.
## Recoverable memory pool

`gpu_bridge.memory.memory_pool.Pool` is a separate, opt-in Python worker component. The original
source must remain recoverable independently (for example, an immutable file).
Unlike a cache keyed by the payload, a ticket holds only an opaque key, size
and digest. Do not capture the input in the reload callback. Keep the ticket
private to the worker. Never discard the only copy of data.

```python
def search(pool, load_immutable):
    ticket = pool.store(load_immutable(), ttl=3)
    if ticket is None:
        return None  # caller uses its normal CPU path
    return pool.count(ticket, b'WARN', load_immutable)
```

The owner must `close()` in `finally`. Reuse tickets across searches. A hit
runs the existing overlapping-match kernel on the stored input and returns
only counters, not the input. `read(ticket, reload)` instead downloads and
verifies bytes. On a miss or device failure both paths reload and verify the
source; missing or changed backing data is an error. Never publish a candidate
count without independent verification. `device` can mean CPU OpenCL.

The pool reserves 1,056 bytes for a pattern and counters inside the 16 MiB
ceiling. LRU and TTL eviction are synchronous; call `refresh()` between jobs.
Unknown or insufficient free space disables and drains the pool. `stats()`
reports logical allocations; evictions count successful admission replacements
and refresh removals, not shutdown. A trusted optional `dedicated(buffer)`
probe must attest each allocation; a non-True result evicts it. Without this
probe or after half a second, dedicated bytes are unknown, not inferred from
free-memory deltas. No per-buffer residency provider ships with this component.

Use `gpu_bridge.memory.object_cache.PoCL` only on approved isolated CPU runners. For a physical
lab, `lab_pool` requires an existing identity-checked Linux binding, explicit
approval, live samples and lab limits. It does not start the external supervisor,
interrupt blocked driver calls or poll while idle. The caller must enforce the
hard deadline and monitoring throughout, including setup and cleanup. No CLI,
shared session or automatic route enables this pool. Measure host peak memory,
driver staging, total CPU time and end-to-end latency separately before use.

## Client memory accounting

In an approved Linux worker, pass `client=(fd, expected_client_id)` to
`lab_pool` only if the supervisor already knows the OpenCL runtime's DRM
client and can keep that descriptor open. Do not open a second client to
measure the first. With no such binding, omit the option.

`pool.client_residency()` reads at most 64 KiB plus one overflow byte from
`/proc/self/fdinfo/<fd>`. It checks the amdgpu driver, bound PCI address and
expected client ID on each call. No descriptor discovery, device opens,
background sampling or new dependencies. The lab guard runs before and after
the read. Failed safety checks drain the pool. Missing, stale, conflicting or
unreadable observations return `None`, not zero or the last known value.

Compare snapshots before upload, after repeated scans and after release.
`vram_bytes`, `gtt_bytes` and `cpu_bytes` are separate resident counters for
**one DRM client**, including any unrelated buffers it owns. They do not
measure process RSS, identify individual OpenCL allocations or change
`stats()['dedicated_bytes']`, admission or routing. Never add duplicate
observations of a shared client. Use independent host memory measurements
to evaluate whether releasing the application's copy actually saved RAM.

Format references: [Linux DRM client statistics](https://docs.kernel.org/gpu/drm-usage-stats.html)
and [amdgpu fdinfo implementation](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/amdgpu_fdinfo.c).
