# Shared application sessions

Use only in an approved isolated lab. On Linux, run `./gpu-bridge session --seconds 30` in the foreground. This prints a JSON `socket` path in a temporary private directory. Set `Q` to that path in trusted clients running as the same user. All such clients can submit work, read aggregate statistics or stop the session. This is not tenant isolation. No TCP listener, user commands, file paths or device parameters are accepted over the socket.

```sh
printf 'retry retry' | ./gpu-bridge send "$Q" logs retry error
printf 'abcdabce' | ./gpu-bridge send "$Q" rgba
printf '%s\n' '{"op":"sum","data":"0102"}' | ./gpu-bridge send "$Q" json
./gpu-bridge send "$Q" status
./gpu-bridge send "$Q" watch
./gpu-bridge send "$Q" stop
```

The first command counts overlapping UTF-8 patterns in up to 1 MiB of bytes. The second compares two concatenated equal-length raw RGBA frames (up to 1 MiB each), not PNG files. The third takes one `run` job. A successful request returns `result` or binary `hex`. A nonzero exit is not a valid result. Programs can also call `shared.exchange(path, request)` directly or send one newline-terminated JSON object per Unix stream connection. Status and stop use `{"status":true}` and `{"stop":true}`.

Native is the default. In an approved isolated CPU OpenCL lab add `--backend pocl --approved-lab`. The first eligible request starts one child. The engine retains search data in its bounded cache between calls, even when idle. Four requests can be grouped over a 4 ms window. Admission closes after 256 connections (including status), stop, or the chosen duration (1–60 seconds). Up to eight clients run concurrently; excess connections may close. Stop cancels device dispatch and allows accepted jobs to finish on CPU within the session deadline. Requests that time out before dispatch are cancelled. A running native calculation may finish after admission closes. Use a short private temporary directory for Unix socket path limits.

Physical mode is **not** the controlled local check. Only in a separately approved disposable lab with a five-second external process-group watchdog, exclusive device access and a recovery plan, use `--backend gpu --approved-lab --seconds 4 --device PCI_ADDRESS`. No automatic selection. Device work is limited to 16 groups and 1 MiB cumulative job data including resize output. The guard requires 2 GiB spare plus 8 MiB at admission, samples no older than 0.5 s and temperature below 65 °C. A hung driver can defeat process termination. A fault disables offload for the remaining session; there is no automatic device retry.

`watch` prints one JSON snapshot per second. Check `last.route` and `failed`, not just the configured backend. `uploads` and `launches` count search data uploads and search kernels. Busy percentage, where available, covers the entire selected GPU, not just this process. Missing metrics are null. `last.cpu_ns` is native wall time; `device_ns` charges the whole candidate batch; `total_ns` includes queueing and verification, not client transport. Startup is reported separately and the first cold observation does not train the warm policy. The policy groups by operation, size bucket, dimensions and pattern lengths. It stops exploring a bucket after a slow observation and needs three warm observations below 80% of native time to qualify. A batch contributes at most one observation per bucket, using the fastest native reference in that bucket. Multiple jobs in a single batch cannot qualify a route on their own. History expires with the session.

`status` includes counts by `operations` and `reasons` plus nearest-rank `p95_total_ns` over the last 256 completed jobs (null before the first completion). `last.queue_ns` measures time from submission to the start of CPU verification. A CPU-only first request skips the intentional batching delay. `calibration` means a trial, `qualified` means the warm timing rule selected the device, and `fallback` means the attempt failed and returned the CPU reference. Qualification here does not imply production readiness.

For repeated `diff` jobs, put the unchanged reference frame first. OpenCL keeps one immutable reference of up to 1 MiB in host and device memory per engine. It reuses the upload only for identical bytes, releases the previous buffer before replacement and clears the cache on close. Session admission still charges each input in full. The native PNG `compare` command does not use this cache.

This is verification mode: every eligible result is checked against the CPU. It does not save the reference computation. `cpu_saved_ns` is deliberately null. A fast kernel alone is not evidence of end-to-end savings. Do not promote to production without separate physical qualification.
