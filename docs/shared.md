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

Use `logs -- --receipt -x` to search for flags as literal strings. Only `logs` accepts positional patterns: provide 1–16, each 1–32 bytes after UTF-8 encoding. Invalid patterns or extra arguments such as `stop extra` cause exit 2 before the client reads stdin or contacts the session.

The first command counts overlapping UTF-8 patterns in up to 1 MiB of bytes. The second compares two concatenated equal-length raw RGBA frames (up to 1 MiB each), not PNG files. The third takes one `run` job. A successful request returns `result` or binary `hex`. A nonzero exit is not a valid result. Programs can also call `gpu_bridge.sessions.shared.exchange(path, request)` directly or send one newline-terminated JSON object per Unix stream connection. Status and stop use `{"status":true}` and `{"stop":true}`.

**Optional binary search requests.** `createBinaryLogScanner(path)` uses
one stream per request. Send `00 47 42 31` (hex), the unsigned four-byte
big-endian log length (1 byte to 1 MiB), a one-byte literal count (1–16),
then each literal as a one-byte length (1–32) and that many raw bytes.
Append the exact log bytes and close the write half. EOF is mandatory within
the same one-second read budget. Newlines are data. Only search is allowed,
with source `node-build`, no controls or receipts and the usual JSON reply.
The same queue, limits and routing apply. Older brokers can reject this
format; the scanner falls back locally and disables further submissions.

Except for binary search requests, requests and replies must be UTF-8 JSON objects without a byte-order mark. The broker rejects duplicate keys and unquoted `NaN`, `Infinity` or `-Infinity` in requests. `exchange` checks replies by the same rules, including nested receipts. Numeric tokens that overflow to infinity are also rejected.

`exchange` checks each success against the request it sent. A stop needs `{"stopping":true}`. Status needs a known backend and a remaining time in the session range. For jobs, the client checks the result type and bounds, including one count per search pattern or the exact resized byte length. It requires a matching receipt only when requested, checks its operation, input length, routing and timing fields, and adds client timings locally. Repeated patterns must have equal counts. A zero difference must agree with frame equality, and an identity resize must return the original bytes.

The client rejects receipts that claim a candidate attempt for a shortcut, qualification on cold startup, or a GPU batch that cannot fit even the initial byte allowance. It counts the job's full logical size and at least one byte per peer. It cannot see the other jobs or reconstruct the actual remaining budget. These checks cannot authenticate a broker or prove general result correctness.

When a status reply includes accounting fields, the client checks them for consistency. Operation and reason counts must agree with the reported history size. Verified and fallback counts must fit the eligible operations and match the reasons when supplied. An empty history has no p95, and `cpu_saved_ns` must be null.

The counts **include** the latest completion (`last`). If the client knows its operation, route, reason or dispatch fields, that combination must fit one row and leave room for the other reported jobs. For example, a verified `diff` cannot take the only operation that could explain a separate `shortcut` if every other job is a `sum`. An omitted `last` leaves the history size unknown unless other fields establish it; an explicit `last: null` means the history is empty.

A session keeps its worker. If `last.cold` is true, every verification so far belongs to the first batch and none can be `qualified`. Completions appear one at a time, so `verified` can be smaller than `last.batch` but not larger for this cold batch. A warm completion needs an earlier verification, which may already have left a full history window.

Before the history window fills, a `qualified` job requires at least four earlier `calibration` completions: one cold start and three warm observations for its own operation. The cold start can be for a different operation. Repeated qualifications can share training, but each distinct qualified operation needs its own three warm observations. For example, four calibrations and two qualified jobs can fit five `sum` jobs and one `diff`, but not four `sum` and two `diff` jobs.

Aggregate counts can rule out impossible histories, but cannot show that the warm samples came from distinct dispatches in the right timing bucket. A full window may have dropped all the training rows.

`last.fallback` contradicts `fallbacks: 0` even without a reason histogram. Only one batch can fail over (up to four jobs), because that failure disables further dispatch. A later `fault` or `stopped` does not count as another fallback. A `reused` completion after a fallback needs a new CPU reference: each group starts empty, and reuse in the failed group would have completed **before** the fallback. The new reference has the same operation and reports `fault`. These checks do not reconstruct a complete timeline.

For both receipts and `last`, reported queue, CPU and device times must be nonnegative integers in nanoseconds. Their sum cannot exceed the reported total. A verified job or fallback needs a positive CPU time: a zero measurement rules out dispatch. Missing stages in a partial `last` give only a lower bound.

All jobs in a batch are queued before CPU verification starts. Each dispatched peer needs at least 1 ns of CPU time, including peers whose results have not appeared in the history yet. Earlier peers may already be included in queue time, so the lower bound for a reported batch is `max(queue_ns, batch - 1) + cpu_ns + device_ns`, not the sum of queue time and all peer costs.

A `qualified` job needs at least 2 ns of CPU time, because a previous positive device time must be strictly below 80% of the current CPU time. Each warm observation that enabled the first qualification needs at least 2 ns of CPU time and 1 ns of device time. The current dispatch can still be slower than the CPU.

With a single completion, its total must equal `p95_total_ns`. For 2–19 completions the nearest-rank p95 is the maximum, so the latest job cannot exceed it. With 20 or more completions, or an unknown window size, a slower latest job is possible.

The client also checks how many attempts, qualifications and required warm observations would have to exceed p95, even if `last` is absent. For example, at most one of 20 completions can be a verification or fallback when p95 is zero.

With p95 at 2 ns, two `qualified` jobs in the same timing bucket need at least four rows above p95 before the window rolls: three warm observations and the earlier qualified job. If the two jobs ran together, each waited for the other’s CPU reference. Otherwise the earlier dispatch needed a positive device time to keep the bucket qualified. Using separate buckets requires more warm observations, not fewer. These checks detect contradictions, not whether the timings are accurate.

GPU allowance must stay within both caps and account for at least one byte per charged group. A debit can precede completion or survive a failed send, so the client does not infer remaining allowance from completed jobs. Missing optional metrics are not evidence of zero activity, and live telemetry is not independently verified.

A broker error is a single `error` string. `send` (including `watch`) prints it once and exits 1 without retrying. A malformed or mismatched reply raises `ValueError` in `exchange` and makes `send` exit 2. Neither a missing nor an invalid reply proves the request was never processed.

Use one line per connection, with a single final newline. The reader rejects any bytes already buffered after the first newline. It does not wait for EOF to check for later writes.

Each JSON frame, including its newline, is limited to 4 MiB plus 4 KiB. `exchange` shares one 12-second socket budget across connect, send and reply reads. Encoding and decoding are outside that deadline. The server allows one second to read a request, up to 11 seconds to wait for its job and a separate second to send a reply. A client timeout does not prove the job never started. A server wait timeout cancels queued work or requests a session stop if the job is still running. A worker exit observed before the GPU debit blocks the send; one detected with a buffered reply invalidates the reply without a refund. These checks cannot predict a later exit.

## Request-specific routing

Share a session only with clients that may learn when their inputs overlap. A `reused` receipt reveals that an earlier job in the group had identical inputs or, for a search, the same data and at least one matching pattern. Timing and aggregate statistics can also reveal reuse even without receipts. Use separate sessions when clients must not learn this about each other.

Add `--receipt` to `send` for `logs`, `rgba` or `json` (or use `"receipt":true` in a socket job). For example:

```sh
printf 'retry retry' | ./gpu-bridge send "$Q" logs retry error --receipt
```

The usual `result` or `hex` stays at the top level. The optional `receipt` describes **that job**, not the most recent completion from any client. Without the flag or field, the reply shape is unchanged. Python callers can read `future.receipt` after `future.result()` succeeds; the socket adds the session's configured `backend`. Receipts do not include payloads, pattern contents, device IDs or client labels. Duplicate JSON fields are rejected. Controls require a single literal `true` field and cannot request receipts.

| Field | Interpretation |
| --- | --- |
| `backend` | Configured session: `native`, `pocl` (CPU OpenCL) or `gpu`. Not proof of execution. |
| `route` | `cpu` means no candidate was accepted. `verified` means the candidate matched the CPU answer exactly. Both return the CPU value so callers never share a mutable list with the backend or another job. |
| `reason` | `calibration` or `qualified` for a verified candidate. CPU reasons include `native-only`, `not-faster`, `budget`, `shortcut`, `reused`, `stopped`, `fallback` (failed attempt) and `fault` (offload disabled). |
| `op`, `bytes` | Operation and first input length only. Not the total budget charge. |
| `queue_ns`, `cpu_ns`, `total_ns` | Time before native work, native wall time, and overall server time since submission. Socket transport is excluded. |
| `batch`, `cold`, `device_ns` | Verified jobs only: candidate batch size, engine startup flag and candidate time for the **whole** batch. Do not add it across peers. |

`send` and `gpu_bridge.sessions.shared.exchange()` add three timings to a requested job receipt. `client_ns` covers request encoding through response decoding, including the connection, server work and socket close. `client_encode_ns` measures framing. `client_decode_ns` includes checking the response against the original wire request and parsing its input buffers again.

The broker does not send these timings. Raw socket clients must measure their own round trip. The client accepts extra fields in `status`, so ignore any fields there named `client_ns`, `client_encode_ns` or `client_decode_ns`. They are not local measurements.

The difference between `client_ns` and `total_ns` includes work on **both** sides of the socket, not just transfer time. `client_ns` excludes CLI startup, preparing the inputs (including hex conversion) and printing the answer. Compare the full application against a separate native baseline before claiming savings.

## Admission and limits

Native is the default. In an approved isolated CPU OpenCL lab add `--backend pocl --approved-lab`. The first eligible request starts one child. The engine retains search data in its bounded cache between calls, even when idle. Up to four ready requests can be grouped without waiting for more arrivals. For concurrent producers, `session --batch-wait-ms 1` allows up to one millisecond for peers if the first job is a device candidate. Values are integers from 0 (default) through 4. `status` reports the configured window, not observed queue latency. Admission closes after 256 connections (including status), stop, or the chosen duration (1–60 seconds). Up to eight clients run concurrently; excess connections may close. Stop cancels device dispatch and allows accepted jobs to finish on CPU within the session deadline. Requests that time out before dispatch are cancelled. A running native calculation may finish after admission closes. Use a short private temporary directory for Unix socket path limits.

Physical mode is **not** the controlled local check. Only in a separately approved disposable lab with a five-second external process-group watchdog, exclusive device access and a recovery plan, use `--backend gpu --approved-lab --seconds 4 --device PCI_ADDRESS`. No automatic selection. Device work is limited to 16 groups and 1 MiB cumulative job data including resize output.

The guard requires 2 GiB spare plus 8 MiB at admission and again after process setup, immediately before launch. Once started, the worker can use that 8 MiB, but the 2 GiB reserve still applies. Samples must be no older than 0.5 s and temperature below 65 °C. Provider lookup, both reads, process setup and the ready reply share one startup deadline within the session. The child checks that deadline and the age of the last prelaunch sample before entering the GPU backend. A later parent reading cannot refresh the copy sent at launch. These checks cannot reserve memory or interrupt a stalled read. A hung driver can defeat process termination.

A fault disables offload for the remaining session; there is no automatic device retry. When the supervisor reports a fault while idle, the next job stays on CPU with reason `fault` without attempting dispatch. A fault detected during an attempt yields `fallback`, and that batch cannot train the policy.

The `gpu_budget` field of `send ... status` reports `bytes_left` and `groups_left` in physical mode, otherwise null. A dispatched job charges its input buffers, every search pattern (including duplicates) and resized output. These are logical bytes, not a VRAM measurement. Admission considers peers in queue order, then rechecks and charges the selected group just before sending it to the worker. A job that does not fit gets its native result with reason `budget`, without launching a worker for that job, using allowance or disabling later smaller jobs. The budget debit commits a physical dispatch. Cancellation recorded before this point prevents both the debit and the send, even if a status reader delayed the decision. After commitment the worker may already be sending: cancellation signals the watchdog but does not refund the attempt, even on pipe failure. A status snapshot is not a reservation. The separate one-shot `run --backend gpu` still rejects an oversized submission as a whole.

Within each group the router keeps the CPU answers it has already computed. Identical jobs can use those answers directly. For searches on the same bytes it scans only missing patterns and returns a fresh list in request order. Even partial reuse returns on CPU (`reused`, or `stopped` on cancellation), before budget or shortcut checks: it does not dispatch, consume device allowance or train the policy. The `cpu_ns` of that peer measures lookup and any remaining native work, not a second full baseline. No candidate supplies these answers. There is no reuse of native answers across groups. The separate `run` path shares CPU references within a group but still charges and checks **all** requested OpenCL jobs.

Within the allowance, identical RGBA inputs, unchanged resize dimensions and searches where every pattern is longer than the input stay on the CPU (`shortcut`). These answers do not start the child, use allowance or train the routing policy. If a job is already over budget, `budget` takes precedence. Native search scans duplicate patterns once, preserves output order and uses non-overlapping counts only for patterns that cannot overlap themselves.

The supervisor checks telemetry freshness before dispatch and after receiving a reply as well as in the watchdog. A stop request signals cancellation without waiting on a blocked pipe writer. When stop or expiry is observed before candidate acceptance, the router discards the candidate and does not train on it. An already computed native answer can be returned with reason `stopped`; queued requests that expire before native work fail. A per-call watchdog also covers the child startup reply. The external physical-lab watchdog remains mandatory.

## Reading session statistics

`watch` prints one JSON snapshot per second. Check `last.route` and `failed`, not just the configured backend. `uploads` and `launches` count search data uploads and search kernels. `last.cpu_ns` is native wall time; `device_ns` charges the whole candidate batch; `total_ns` includes queueing and verification, not client transport. Startup is reported separately and the first cold observation does not train the warm policy.

`temperature_c` and `gpu_busy_pct` are null outside GPU sessions, after cancellation or failure, at a session or worker deadline, and when the latest sample is missing, future-dated or older than 0.5 s at snapshot time. Reading status does not poll the device or trigger a fault. Each new temperature clears the previous busy percentage while the optional counter is read. A null percentage means unavailable, not idle; the counter covers the entire selected GPU, not just the worker.

The client checks the types and ranges of these fields (temperature from 0 °C up to but excluding 65 °C and integer busy percentage from 0 to 100). Zero temperature is a wire-format boundary; the device provider requires a strictly positive reading. The broker checks for failure after taking the sensor snapshot. The client rejects live readings when `failed` is true or the reported history shows `fallback`, `fault` or `stopped`, even when the flag is omitted. A fallback or fault contradicts `failed: false`; a stop alone does not. These checks do not establish freshness on arrival. In particular, `remaining_s` can round to zero just before expiry.

The router groups timings by operation, input size bucket, dimensions and pattern lengths. For each bucket it keeps up to five warm observations for this session. Each batch contributes at most one: the whole dispatch time paired with the fastest CPU reference among the selected jobs in that bucket. One batch cannot qualify a route by itself.

- **History check:** Fewer than three observations allow calibration only. Three or more can qualify the bucket. In either case, every recorded dispatch must have taken strictly less than 80% of its paired CPU time. A slow observation blocks further trials for that bucket.
- **Current job check:** Two searches of the same size can take very different amounts of CPU time. Before dispatch, every retained dispatch time must also be strictly below 80% of the current job’s measured CPU time. A job that misses this threshold returns its CPU answer (`not-faster`) without spending allowance or adding a sample. Other jobs in the same batch can still qualify. With no history yet, there is no dispatch cost to compare; calibration still requires a positive CPU time.

`status` includes counts by `operations` and `reasons` plus nearest-rank `p95_total_ns` over the last 256 completed jobs (null before the first completion). `last.queue_ns` measures time from submission to the start of CPU verification. A first request ruled out before batching skips the intentional delay. If the current job’s CPU time rules it out later, it may already have waited for peers. `calibration` means a trial, `qualified` means the warm timing rule selected the device, and `fallback` means the attempt failed and returned the CPU reference. Qualification here does not imply production readiness.

For repeated `diff` jobs, put the unchanged reference frame first. OpenCL keeps one immutable reference of up to 1 MiB in host and device memory per engine. It reuses the upload only for identical bytes, releases the previous buffer before replacement and clears the cache on close. Session admission still charges each input in full. The native PNG `compare` command does not use this cache.

This is verification mode: every eligible result is checked against the CPU. It does not save the reference computation. `cpu_saved_ns` is deliberately null. A fast kernel alone is not evidence of end-to-end savings. Do not promote to production without separate physical qualification.
