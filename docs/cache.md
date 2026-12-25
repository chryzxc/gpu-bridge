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

`object_cache.PoCL()` extends the existing CPU-only `resident.PoCL` using the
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
