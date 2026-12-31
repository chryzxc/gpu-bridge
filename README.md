# GPU Bridge

Your CPU can be busy running a build or analyzing logs while your GPU sits idle. Installing a GPU doesn't change how those programs run. To use it, an application needs a version of the work the GPU can do and a way to send it the data.

GPU Bridge is an experimental Linux toolkit that provides both for a few common tasks: searching logs, summing bytes, comparing images and resizing them. You choose which operation to hand off without rewriting the rest of your application.

[Adaptive lab routing and live events](docs/adaptive.md) can infer operations from input shape, capture module-local Python byte sums, and switch from checked trials to sampled verification in an explicitly approved experiment. It does not intercept unrelated programs or enable the installed CPU service to use a GPU.

[Architecture and folder guide](docs/architecture.md) · [Quick start](#quick-start) · [Shared sessions](#shared-sessions)

## Where an idle GPU can help

Take a tool that compares two screenshots after a build. The CPU still runs the build. But each pixel can be compared with its counterpart independently, so a GPU can check many pixels at once and return a count of how many changed.

Repeated searches offer another opportunity. A lab worker can keep a log in a GPU buffer and search it for new patterns without uploading the whole log each time. If the application can reload the original, it can release its own copy. This uses GPU memory (VRAM) for specific data, not as extra system RAM or swap.

**The goal is to free up CPU time and RAM, not to keep the GPU busy.** For a small log, copying it to the GPU can take longer than searching it on the CPU. GPU Bridge defaults to the CPU. Physical GPU trials require an approved isolated lab, where you can compare results and measure the full cost of transfers and verification. Faster execution and lower RAM use remain unproven.

| I want to… | Start here |
| --- | --- |
| Submit a batch from any language | [JSON command line](#quick-start) |
| Count overlapping matches in cached data | [Python search example](#application-search) |
| Search the same buffer for several callers | [Node.js `prepareLog` example](#search-one-input-for-several-callers) |
| Process a build log without keeping the whole stream | [Streaming report](#stream-a-build-into-a-report) |
| Compare two images | [CPU image comparison](#compare-images-on-the-cpu) |
| Share a worker and inspect routing decisions | [Shared sessions](#shared-sessions) |
| Understand GPU storage and its limits | [Recoverable pool](docs/cache.md#recoverable-memory-pool) · [Residency accounting](docs/cache.md#client-memory-accounting) |
| Evaluate an offload candidate | [How it works](#how-it-works) · [Safety controls](docs/trial.md) · [Qualification](docs/qualification.md) |

## Multiple AI agents in a sandbox or on a server

Suppose several coding agents investigate the same failed build. One looks for timeouts, another checks for missing dependencies, and a third compares screenshots. Instead of giving each agent a copy of the full log, a coordinator can [prepare it once](#search-one-input-for-several-callers), batch the searches and return match counts. The screenshot tool can submit a separate comparison.

In an approved isolated lab, trusted tools running under the same Linux account can use a [shared worker](docs/shared.md). Keep separate trust groups in separate sandboxes. Any client with access to the session can stop it.

GPU Bridge handles only the operations those tools submit. It doesn't run the AI models or speed up an entire sandbox. We haven't measured CPU or RAM savings for this workflow.

## Quick start

Use an approved isolated environment. The default route needs Python only. Check optional imports and the FFmpeg executable without opening a device:

```sh
./gpu-bridge doctor
printf '%s\n' '{"op":"sum","data":"0102"}' '{"op":"auto","data":"616161","keys":["6161"]}' | ./gpu-bridge run
./gpu-bridge compare before.png after.png
```

`run` reads through EOF and returns one JSON document. The example returns `results` of `[3,[2]]`. Binary results use `{"hex":"..."}`. `requested` is not proof of execution: check `route` and `fallback`. A `pocl` or `gpu` route means the entire candidate batch matched the CPU reference. The caller receives the CPU values even on a match, so changing one search result cannot change another. `elapsed_ns` includes stdin wait and verification, not interpreter startup or printing. Invalid batches fail as a unit. Supply up to 64 lines, 5 MiB encoded and 4 MiB of reserved binary output. Jobs normally take up to 1 MiB per buffer; zlib input gets 1 KiB extra framing space for round trips. Decoded data remains capped at 1 MiB.

For repeated searches, put requests for the same bytes next to each other. CPU verification scans each distinct pattern once per identical input within a four-job group. RGBA comparison skips equal blocks and resize copies repeated output rows. Within each four-job OpenCL group the engine combines adjacent searches with up to 16 distinct patterns, preserving duplicates and result order. It builds only the kernel families needed. This saves launches, not the independent CPU verification. `tests/test_fusion.py` compares separate and fused CPU OpenCL searches with separate and grouped native CPU searches. Its eight warm rounds rotate the order and check all four paths against known counts. These timings exclude startup and do not measure physical GPU or whole-application performance.

### Streaming logs and screenshots

```sh
./gpu-bridge logs ERROR WARN retry < build.log
./gpu-bridge compare before.png after.png
```

`logs` reads stdin through EOF in 256 KiB blocks and returns `counts` in argument order. Supply 1–16 literal UTF-8 patterns of 1–32 bytes each. Matches can overlap or cross block boundaries. Only the last 31 bytes or fewer carry over. The report omits log text, patterns and image paths.

Both commands inherit `GPU_BRIDGE_SESSION` when configured. Eligible blocks or raw image tiles go to that trusted session, not the file paths. **Use `--native` to keep all input in the client.** Without a session, processing stays local. Each command allows at most four session requests and one second of cumulative routing time, excluding waits for new input. After a connection failure the remaining jobs stay local. These limits do not cap how much stdin the command can read.

`jobs` lists the first 256 blocks or tiles in order, including their route, reason and any worker receipt. `job_count` and `omitted_jobs` cover longer streams. `mixed` means the client and worker both handled jobs. A receipt with `backend: native` is CPU work, not GPU acceleration.

`compare` decodes PNGs locally with Pillow. It counts differing converted 8-bit RGBA pixels, including alpha, and returns `identical`, `different_pixels` and `pixels`. A difference is a valid result, not a command failure. Use equal-size, single-frame PNGs up to 9 million pixels, 8192 pixels per side and 40 MiB per file. Comparison is tiled; the decoder can still hold both images in memory.

In an approved isolated CPU lab, add `--backend pocl --approved-lab` to `run` for verified CPU OpenCL. For **separately approved disposable GPU labs only**, follow [the lab checklist](docs/trial.md), including an external five-second process-group watchdog. Use `run --backend gpu --approved-lab --device PCI_ADDRESS` with the exact canonical slot. This is not the limited local check. One invocation uses one supervised session with a four-second internal budget and at most 1 MiB combined inputs, patterns and resized output. Both OpenCL paths accept only `sum`, `diff`, `resize` and `search` after inference. A rejected result can return the native answer; failed admission, telemetry loss or deadline expiry can instead stop the command. No service is installed and no hardware speedup is assumed.

### Submit work from an application

Use UTF-8 JSON without a byte-order mark. `run`, `route`, `worker`, `send ... json`, the session socket and `gpu_bridge/routing/warm_io.py` reject duplicate object fields and unquoted `NaN`, `Infinity` or `-Infinity`. Decimal and exponent tokens must decode to finite numbers. Repeated entries in a pattern array are valid and keep their positions.

In an approved isolated environment, send one JSON object per line to the native adapter. For example, this counts overlapping matches of `aa` in `aaa`:

```sh
printf '%s\n' '{"op":"auto","data":"616161","keys":["6161"]}' | python3 -m gpu_bridge.routing.warm_io
```

The reply is `{"result": [2]}`. Use hex strings for bytes, `other` for a second packed RGBA image, `keys` for patterns or `dims` for `[width,height,new_width,new_height]`. Auto mode rejects ambiguous requests. Use explicit `sum`, `compress` or `decompress` for plain bytes. Binary responses use `hex`. The adapter accepts up to 256 lines per invocation. It never scans processes or starts a service.

Python callers can share one `gpu_bridge.routing.warm.Router` and submit `gpu_bridge.routing.warm.Job` objects from different producers. The queue holds 16 jobs, raises `queue.Full` on overload and groups up to four submissions. `Router` waits up to four milliseconds for peers of an eligible device job by default; `batch_wait_ms=0` drains only ready jobs, as the shared session does by default. Read each future outside the worker thread. The router keeps the last 256 timings in `history`, not input contents. Close it with a context manager. Device resources expire after an idle interval. Backend faults disable further trials on that router. Use only trusted in-process CPU backends here; a thread cannot interrupt a stalled driver.

`gpu_bridge.routing.warm_io.screenshot` uses Pillow for single-frame PNGs. `gpu_bridge.compute.warm_media.video` uses FFmpeg for trusted, short Matroska fixtures and returns silent lossless FFV1 at the requested frame rate. Codecs and zlib stay on CPU. Only pixel comparison, nearest-neighbor resizing, byte sums and multi-pattern search have OpenCL kernels. The hosted rehearsal installs Pillow and FFmpeg alongside the CPU OpenCL dependencies.

For a separately approved disposable lab only, `gpu_bridge.devices.warm_lab.run` accepts immutable groups of jobs and [explicit limits](docs/trial.md). It supervises one child across groups, checks identity and telemetry through shutdown, and rejects mismatches. An external watchdog is still mandatory. This is not the single-call local check. No device is enabled by default.

Calibration compares backend time against native time by operation and size. Verification still runs on the CPU. To assess end-to-end benefit, use `./gpu-bridge assess < measurements.json` on independently collected [paired application measurements](docs/qualification.md). It reports why each cold or warm phase failed, including cases where only one execution order wins. It does not probe hardware, change policy or authorize deployment.

### Scan application output

In an isolated test environment, pipe a completed log into the CPU-only adapter:

```sh
printf 'warning: retry retry\n' | python3 -m gpu_bridge.api.logscan warning retry
```

The JSON counts follow argument order (`[1, 2]` here). Matches are case-sensitive,
include overlaps and never span logs. Input is 1 byte to 1 MiB; supply 1–16 UTF-8
literals of 1–32 bytes each. No log content is returned. Use only non-sensitive
patterns on the command line. This counts literals, not test outcomes.

Python callers can pass `gpu_bridge.api.logscan.scan((first, second), (b'warning', b'retry'))`
with up to 16 nonempty byte strings totaling at most 1 MiB. Only a trusted
[disposable lab supervisor](docs/trial.md) may supply `approved=True`, validated
`limits` and optional `cancel` to use `gpu_bridge.devices.lab_linux.run_batches`. Never derive these
from application input. Keep the external watchdog and telemetry active. `native`
and `retry` are CPU results; `verified` includes worker counters and CPU validation,
not proof of speedup. The hosted test compares the same captured test-runner output
on native CPU and CPU OpenCL, excluding generation, including worker startup.


## Automatic routing for a sandbox

The optional [on-demand CPU service](docs/service.md) lets a socket manager start a worker when a participating tool connects. The repository includes user-unit templates only. Nothing starts on checkout, and this service never selects a GPU.

A trusted supervisor can set `GPU_BRIDGE_SESSION` once for its child tools to the absolute socket path printed by an approved [shared session](docs/shared.md). Those tools can keep using `./gpu-bridge run` without selecting a backend for each job. No session variable means local CPU by default. `--backend native` always keeps the input local.

The client sends eligible searches, byte sums, image comparisons and resizes with at least 64 KiB of input to that session. It skips known shortcuts, submits at most four jobs per invocation and shares a one-second socket deadline across them. If the broker is unavailable or rejects a job, the client finishes locally without retrying the broker. A timeout does not cancel work the broker already accepted.

`route: session` means the broker answered, **not** that a GPU ran. `mixed` means some jobs stayed local. Check each indexed receipt for the backend, route and reason. The worker still enforces its own qualification, time and device limits.

Only inherit this variable within a trusted group: eligible input bytes go to the worker. A same-user socket is not tenant isolation. Clear the variable when the session expires. This does not start a service, intercept unrelated commands, change Node defaults or move process memory automatically.

## Shared sessions

Use a [bounded foreground session](docs/shared.md) to submit work from multiple trusted processes and reuse search buffers. Add `--receipt` to a `send` job to see its own route, reason, server timings and client round-trip time rather than another client's latest completion. `send ... status` reports aggregate statistics and remaining GPU allowance. By default, a session groups ready jobs without waiting. For concurrent clients, `session --batch-wait-ms 1` allows a short wait for more device work. Within a group, repeated requests can reuse CPU answers without another dispatch. No background installation or automatic interception.

## From any application (isolated lab only)

Any language with a subprocess API can submit an overlapping UTF-8 search. No agent, daemon, network listener or application plugin is required. Use a private pipe and synthetic inputs:

```sh
printf '%s\n' '{"text":"ababa","patterns":["aba","ba"]}' | ./gpu-bridge route
./gpu-bridge hotspots --approved-lab --samples 5
```

`route` consumes one line (64 KiB including newline), returns counts in order, `status`, `reason`, `seconds` and `saved_ms`. The example returns `[2,2]`. The standalone CLI never authorizes hardware. Bad requests exit 2; search failures exit 1. `hotspots` ranks visible Linux processes each second by short name, reporting 100% per occupied logical CPU. Names can collide or be sensitive. No command arguments, environment, process memory or files from other applications are inspected. Short tasks can be missed. A busy process alone has **unknown** eligibility; the application must supply a supported operation. Neither command redirects running programs.

### Stream a build into a report

The manual CPU workflow feeds its test runner's combined output to
`node/build-report.cjs`. It keeps the existing synthetic test log visible with
`tee` and appends **only literal counts and byte length** to the GitHub Actions
job summary. It does not run on push. The counts are not a pass/fail verdict.

For an npm project in an approved isolated environment, set `BRIDGE_DIR` to
this checkout and run the following in Bash from the project's root:

```bash
set -o pipefail
npm --offline --silent run build 2>&1 | node "$BRIDGE_DIR/node/build-report.cjs"
```

This replaces the displayed log with one JSON object, for example
`{"via":"node","bytes":11,"ERROR":0,"WARN":1,"retry":1}` for `WARN retry`
followed by a newline. Use `--markdown` for a job summary. `pipefail` keeps
an unsuccessful build from turning green when reporting succeeds; a reporting
failure also fails the pipeline. Only use trusted builds with synthetic inputs.
The reporter does not sandbox the build. npm offline mode does not prevent
build scripts from accessing the network.

The reporter uses Node.js 18+ on Linux with no third-party packages. It reads
stdin to EOF, counts case-sensitive bytes across 64 KiB blocks and keeps only
four bytes of overlap. Empty input reports zeros. It never prints input text,
creates a log file, contacts a session or selects a device. The hosted screen
uses Bash and npm to exercise a disposable package with no dependencies.

### Node.js build logs

In an approved isolated environment, use the CommonJS adapter with a completed
build log. It needs only Node.js 18+ on Linux. Reuse one scanner across builds:

```js
const {createLogScanner} = require('./node/build-log.cjs');
const scan = createLogScanner(); // no socket or subprocess
async function summarize(output) {
  const {counts: [errors, warnings, retries], via} = await scan(output);
  return {errors, warnings, retries, via};
}
// Example: await summarize(Buffer.from('WARN retry\nERROR retry\n'))
// {errors: 1, warnings: 1, retries: 2, via: 'node'}
```

Pass a Buffer (1 byte to 1 MiB), optionally followed by an array of 1–16 UTF-8 strings
(1–32 bytes each). The defaults are `ERROR`, `WARN`, `retry`. Counts include
overlaps and preserve duplicate positions. These are case-sensitive byte matches,
not line counts or a build verdict. Invalid inputs reject rather than truncate.
Local counting runs synchronously, even though `scan` returns a Promise.

To opt in, use `createLogScanner(path)` with the absolute Unix socket path of
an existing [trusted same-user session](docs/shared.md) from the lab supervisor.
Never take the path from a build or send private logs. This sends the entire
log and patterns as hex. With a matching broker, use the separate export
`createBinaryLogScanner(path)` to send the same snapshot and literals as
raw bytes instead. This avoids hex expansion on the socket, not the snapshot
or CPU verification. It does not retry in JSON or guarantee a speedup. Start with a native session; the scanner does not
start, stop or select a backend, or grant permission to use a GPU.

* `node`: local by default, below 64 KiB, while another submission is outstanding
  on this scanner, or after a session error. The size cutoff is not a measured win.
* `session`: one connection per submission, without launching the CLI. The client
  checks count shape, bounds and duplicate agreement, not general correctness.
  This says nothing about the device used or whether the search ran faster.
* `fallback`: a failed connection, busy/error reply, invalid frame or socket
  timeout disables the session for this scanner. It counts the saved bytes in
  Node without retrying. The one-second socket budget is cooperative, excludes
  encoding and local work, and cannot cancel a job already accepted by the broker.

### Search one input for several callers

`prepareLog` copies one Buffer (1 byte to 1 MiB). Use a new handle when the
input changes. No broker is needed by default.

```js
const {prepareLog} = require('./node/build-log.cjs');
async function inspect(output) {
  const input = prepareLog(output);
  try {
    const build = await input.batch([['ERROR', 'WARN'], ['WARN', 'retry']]);
    const warnings = await input.batch([['WARN']]); // via: 'cache'
    return {build, warnings};
  } finally {
    input.close();
  }
}
```

Supply 1–16 groups of 1–16 literals each, at most 16 distinct literals across
all groups. Each row in `counts` follows its group's order, including duplicates.
The handle keeps up to 16 recent counts. A full hit sends nothing. Otherwise
`via` describes the missing literals only: one local scan, one binary session
request, or local fallback. `prepareLog(output, path)` opts into the same
trusted session and limits as `createBinaryLogScanner`. Each remote miss still
sends the full input once; this is not persistent GPU storage. Cached session
counts inherit the same trust assumptions as the original reply.

Await each batch before starting another or closing. Busy handles reject work
rather than queue it. Close clears the owned buffer and cache, not copies in
other processes or temporary allocations. Limit live handles in the application.

### Hosted search comparison

The manual CPU workflow also requires Node.js 18+ and runs `benchmarks/screen_test.py` on the hosted runner. `benchmarks/screen.cjs` compares in-process Node search against one new CLI process per job, including serialization and startup. It alternates order across 30 pairs per synthetic fixture (logs, source, overlapping matches), checking each against known counts. `NODE_SCREEN` reports median and nearest-rank p95 in milliseconds. The separate `CPU_OPENCL_SCREEN` compares native, fresh upload and resident search on a different corpus using PoCL on CPU. See [measurement scope](docs/trial.md). Neither comparison qualifies hardware or changes routing.

`SESSION_SCREEN` compares the same synthetic 64 KiB, 256 KiB and 1 MiB build
logs in Node, through JSON and binary requests to the same persistent native
CPU session, and through a fresh
native `gpu-bridge run` process per search. Each KiB has one `ERROR`, two
`WARN` and three `retry` matches. Each size gets one warm-up round and 32
measured rounds. Each path runs eight times in each position and goes
first in half its pairwise comparisons. `session` means JSON; `binary`
uses the same CPU backend with raw bytes. A wrong count,
unexpected route or session fallback fails the screen.

Times cover each call from a ready Node Buffer through the decoded result,
including serialization and IPC where applicable. The CLI includes process
startup and exit; the session opens a new socket per search. `SESSION_SETUP`
reports the session's one-time launch to socket readiness separately. The
screen reports medians, nearest-rank p95 and paired wins, not build time.
The CLI and session paths also differ in transport, so their difference does not
isolate startup cost. No GPU is used or qualified by this comparison.

### Fixed application smoke check

On the approved hosted CPU runner, `node benchmarks/once.cjs | python3 -B -m gpu_bridge.bench.once` sends synthetic log lines to a single PoCL search. It requires verified counts `[128, 256, 0]` for `ERROR`, `retry`, and `timeout`. No agent or application logs are needed. `seconds` includes verification, not Node or Python startup.

Only under the [controlled trial rules](docs/trial.md), an external supervisor may pass both `--approved-lab` and `--device PCI_SLOT` to the Python process. It must enforce an independent five-second deadline and monitor telemetry. The flags alone do not provide that protection. Any fallback or mismatch fails the check. This does not enable application routing or prove a speedup.

### Trusted one-shot supervisor

A separately approved disposable GPU lab can call `gpu_bridge.api.workloads.one(binary_input, **policy)` with the same pipe format or `gpu_bridge.api.workloads.route(data, keys, **policy)` with immutable bytes (up to 1 MiB) and a tuple of patterns. Never take policy from the requesting app. Follow [trial controls](docs/trial.md) including an external watchdog. Use a fresh supervisor per approval; stop and quarantine on failures. Not for production or the limited local smoke check.

The supervisor supplies `approved=True`, `limits` (lab_guard.Limits), a nonempty `runtime` fingerprint including the current driver, device and build, and three independently reviewed `Session(case, name, pairs)` records. Compute `case` at measurement time with `case_id(data, keys, limits, runtime)`. Use independent, exact, fault-free sessions under the [safety criteria](docs/plan.md); verify provenance and freshness externally. `pairs` is a tuple of 30–10,000 paired end-to-end (CPU ms, trial ms) tuples per session. Each must improve median time by at least 15% without worsening p95 by more than 5%. Memory-only wins are not used here.

These are lab screening thresholds, not application acceptance criteria. [Cold PoCL calibration](docs/routing.md#measuring-a-cold-route) uses the same percentages on CPU OpenCL. Its measurements cannot qualify a physical GPU. A [shared session](docs/shared.md#reading-session-statistics) uses a separate warm timing rule. In either the one-shot supervisor or a shared session, `qualified` describes why the router chose a candidate, not whether the application ran faster.

The [whole-application screen](docs/qualification.md) requires more than 20% lower median wall time, no p95 regression and lower total process CPU time, separately for cold and warm runs. In each phase, more than half the pairs must also beat native wall time by more than 20%, both overall and in each execution order.

One-shot cases that meet the lab criteria use the guarded Linux batch search with bounded device block reuse inside one job and CPU verification. No cross-request VRAM retention. Missing evidence selects CPU. Recoverable trial failures use the native result within budget; cancellation or deadline exhaustion does not return partial results. `saved_ms` is the historical median of CPU session medians minus this verified call's elapsed time, not a simultaneous measurement. It can be negative and is null without verified offload. No qualifying hardware profiles ship with the project.

## How it works

1. **Submit an operation.** For example, `616161` is the hex encoding of `aaa`. Searching for `6161` (`aa`) gives two overlapping matches.
2. **Choose the execution path.** The default batch runs on the CPU. A shared session can group work and reuse buffers. GPU execution requires separate approval and safety checks.
3. **Check the result.** The supervised batch compares candidate output with the CPU reference. Inspect the route and fallback reason, not just the requested backend.
4. **Measure the tradeoff.** Compare end-to-end latency, total CPU time and peak host memory with the native application. A buffer allocation alone does not prove that data stayed in VRAM.

**Today:** `Bridge.search()` runs on the CPU. Even in `auto` mode, the only alternative to native search is an explicitly enabled CPU lab experiment. It uses PoCL to run OpenCL on the CPU, not on a physical GPU.

**Production design, not the lab policy:** The diagram shows a possible path after qualification. In contrast, an explicitly approved `session` can collect calibration observations before a route qualifies. The session computes the CPU reference first and does not retry a failed device. Detection alone never enables offload.

```mermaid
flowchart TD
    App[Application submits a supported operation] --> Gate{GPU approved, safe and faster for this workload?}
    Gate -->|No or unknown| CPU[Run on CPU using original data]
    Gate -->|Yes| Cache{Reusable copy in VRAM?}
    Cache -->|Yes| GPU[Run on GPU]
    Cache -->|No| Upload[Copy input to GPU]
    Upload --> GPU
    GPU --> Check{Result verified?}
    Check -->|Yes| Result[Return result to application]
    CPU --> Result
    Upload -->|Failure| Retry{Safe to retry within deadline?}
    GPU -->|Timeout or device loss| Retry
    Check -->|No| Retry
    Retry -->|Yes| CPU
    Retry -->|No| Error[Return an error, not partial data]
```

For example, when comparing many images against one reference, the GPU could keep the reference in VRAM and return only the number of changed pixels per image. The application keeps the original so a failed upload or lost device never leaves the GPU holding the only copy. The decision to offload must account for setup, transfers and verification, not just computation time.

## Command line

From the repository root in an approved disposable CPU lab, use Python 3.10 or newer. Commands print JSON except for the text dashboard. Nothing starts automatically.

```sh
./gpu-bridge status
./gpu-bridge search ababa aba ba
./gpu-bridge benchmark
```

`status` reports the command’s policy, not live GPU utilization. `search` returns `{"route": "native", "counts": [2, 2]}` in pattern order. Use synthetic text only: command arguments may appear in shell history. Supply 1–16 patterns of 1–32 UTF-8 bytes each. `benchmark` reports the median of five verified native searches on synthetic data, excluding setup. It does not measure GPU performance or change routing.

Only in a **separately approved GPU lab**, `./gpu-bridge detect --approved-lab` uses PyOpenCL to count visible GPUs with PCI information and how many report non-shared memory. It does not run a kernel, qualify devices or enable GPU execution. An unavailable runtime produces an error rather than a misleading count of zero.

### Batch scheduling and monitoring

An application can start `./gpu-bridge worker` as a child process with private pipes. Send one JSON request per line, read one response, then close stdin to stop it. For example, in the CPU lab:

```sh
printf '%s\n' '{"jobs":[["ababa",["aba","ba"]],["aa",["a"]],["aa",["a"]]]}' \
  '{"dashboard":true}' '{"stats":true}' | ./gpu-bridge worker
```

The first response contains `[[2, 2], [2], [2]]` in submission order. The worker searches `aa` first, reuses that result once, then searches `ababa`. The next responses show the same worker’s dashboard and machine-readable counters. No service installation, network listener or GPU computation is involved.

`./gpu-bridge dashboard --samples 3` shows the new command’s own CPU time and peak RAM, not another process’s jobs. Only in a separately approved GPU lab, `dashboard --approved-lab` also reads available VRAM and `detect --approved-lab --details` groups devices by screening outcome. A candidate is not a qualified device. See the [worker protocol and limits](docs/worker.md).

### Offload monitor

To inspect an existing trial in an approved lab, pipe a trusted supervisor’s newline-delimited JSON into the HTML viewer. Use a **new** file in a private directory. Open the file in a browser; it refreshes while input is open and becomes a static report at EOF.

```sh
python3 -m gpu_bridge.tools.offload_view trial.html < trial.jsonl
```

Each outcome needs `status` (`verified`, `native`, `retry` or `timeout`) and elapsed `seconds`. Optional `peak` is the maximum temperature in °C. The report keeps the latest 50 rows. Session totals retain timeouts, failed trials and invalid or unknown records even after those rows scroll out. Host samples show the latest reading and the highest observed value for each metric across the input stream. Missing values do not reset earlier peaks. These are sampled host peaks, not per-job measurements; brief spikes can be missed. It displays what the supervisor reports; it cannot independently verify a GPU launch. The CPU worker does not emit this format.

For a separate host activity view in an **approved GPU lab**, set `PCI_SLOT` to the approved device’s canonical PCI address. Both tools use only the Python standard library.

```sh
python3 -m gpu_bridge.tools.offload_sample --approved-lab --slot "$PCI_SLOT" --seconds 10 | python3 -m gpu_bridge.tools.offload_view activity.html
```

The sampler reads aggregate CPU usage and, where Linux exposes them, GPU busy percentage, used VRAM and temperature. It skips device counters while suspended. Missing readings appear as dashes, not zero. Samples do not count as jobs: other applications can use the same GPU. This one-second display is not a safety watchdog. A supervisor can interleave sample records and outcomes in one stream. Neither command runs a workload, changes routing or starts a network service.

## Application search

This example counts overlapping matches in the approved CPU lab. Both `aba` and `ba` occur twice in `ababa`:

```python
from gpu_bridge.api.bridge import Bridge

bridge = Bridge(mode="auto")
bridge.cache("sample", b"ababa")
assert bridge.search("sample", (b"aba", b"ba")) == [2, 2]
assert bridge.route == "native"
```

The named store holds host bytes. See [routing and calibration](docs/routing.md) for the isolated CPU experiment and opt-in device inventory. These are not hardware qualification results.

The experimental [recoverable memory pool](docs/cache.md#recoverable-memory-pool) can search a stored buffer without downloading the input. It is not system swap, and allocated bytes are not proof of dedicated VRAM residency or RAM savings.

The [volatile object cache](docs/cache.md) is a separate worker component. The [Sysman reader](docs/intel.md) is an experimental telemetry interface, not a hardware support claim.

## Read-only device probe

On an explicitly approved disposable Linux lab machine, run this read-only diagnostic:

```sh
python3 -m gpu_bridge.devices.probe
```

It reports `total_mib` and `free_mib` for exactly one recognized graphics controller. A snapshot is not a reservation. The probe stops rather than guessing between devices. It does not launch a kernel. The old `--exercise` path is disabled; lab computation requires a supervisor.

## Hardware abstraction

The application works with byte counts and temperatures, not GPU model names. A trusted provider reads telemetry for a PCI address; a separate OpenCL worker must independently match that address and vendor. A new monitor does not require changes to search, caching or recovery. See the [provider contract](docs/trial.md#telemetry-providers) for dependencies and limits.

Discovery is not approval. Native execution remains the default. No physical device is qualified, and shared memory is not counted as spare VRAM.

## Current capabilities

| Capability | Status |
| --- | --- |
| Share work between trusted processes | [Bounded foreground broker](docs/shared.md) with per-job receipts and native fallback |
| Count matches, sum bytes, compare or resize packed RGBA | Native and opt-in, CPU-verified OpenCL paths in `run` and `session` |
| Read video memory usage | Implemented in `gpu_bridge/devices/probe.py` |
| Compare a synthetic OpenCL operation with a CPU result | Experimental code; execution gated |
| Count changed pixels in RGBA8 batches | CPU implementation in `gpu_bridge/compute/rgba.py`; [evaluation protocol](docs/validation.md) |
| Model admission, cancellation, deadlines and device loss | CPU-only model in `gpu_bridge/routing/simulation.py`; no hardware access |
| Cache disposable objects and handle device loss | [Separate cache](docs/cache.md) with a CPU OpenCL backend and simulated device loss |

## Discover CPU patterns without application rules

In an explicitly approved isolated Linux lab only, `./gpu-bridge discover --approved-lab --samples 10` takes a baseline and ten more snapshots one second apart. No application integration or list of executable names is needed. The command exits after 3–60 intervals; it does not start a daemon.

It compares user and kernel CPU counters for the same PID and start tick in adjacent snapshots. A hot interval averages at least half a core. Three hot intervals suggest recurring work. If at least half the hot CPU time is kernel time, investigate system overhead first. Otherwise three intervals at 1.5 cores or more suggest looking for parallel regions. These thresholds are heuristics, not measured GPU break-even points.

The report ranks up to 20 anonymous process profiles by CPU time in hot intervals. It includes no names, IDs, arguments or input data and saves no history by default. Only same-owner process directories among the first 4,096 numeric entries per scan are considered. Short-lived tasks, inaccessible processes and separate worker processes can be missed or undercounted. A process can also change programs without changing PID and start tick.

`eligibility` stays `unknown`: CPU counters cannot identify an algorithm or establish that a GPU implementation would be correct or faster. Discovery never opens a GPU, intercepts calls or changes routing.

### Behavioral fingerprints and optional learning

Discovery groups similar behavior across processes before applying the display limit. `opportunities` ranks groups for investigation, **not automated dispatch**. The same program can change groups; different algorithms can share a fingerprint. No program names or operation lists are used.

A signal counts when present in at least half a process's valid intervals: CPU use of at least half a core, at least 1,000 minor plus major page faults per second, or at least 250 ms of block I/O delay per second. The CPU class distinguishes user and kernel time. Concurrent signal types in the observation period give `mixed`. `wide` means at least 1.5 cores in at least half the intervals. Page faults do not establish memory bandwidth or pressure; delay accounting may be unavailable or zero. Quiet work can go unclassified.

In the same approved isolated lab, add `--learn` to `discover` to remember the last 32 complete scans in `~/.gpu-bridge-patterns/history.json`. Each stores only bucket labels and mean cores (CPU seconds divided by summed process observation seconds), once per group with at least one process observed for three valid intervals. Empty scans age out old observations. A scan hitting the process limit skips learning. No history is read without the flag. A locked, malformed or insecure store fails closed.

`baseline_cores` is the median of matching prior scan means, excluding the current scan. Confidence describes repetition only: low below three valid windows for the longest observed member, medium otherwise, high after three matching prior scans with sufficient current evidence. Priority weights current CPU seconds by `1 + prior_runs / 32` and discounts low confidence to one quarter. No GPU performance, speedup or correctness is inferred.

## Compare images on the CPU

Each image is a `(width, height, bytes)` tuple with tightly packed RGBA8 pixels. Pass an iterable of 1–32 equally sized candidates. Each image is limited to 16,777,216 pixels. A change in any channel counts once, even if the pixel is transparent. Invalid inputs raise `ValueError`; no partial results are returned, although earlier candidates may already have been compared.

```python
from gpu_bridge.compute.rgba import compare_batch

reference = (1, 1, bytes([0, 0, 0, 255]))
changed = (1, 1, bytes([255, 255, 255, 255]))
print(compare_batch(reference, [reference, changed]))  # [0, 1]
```

The comparison skips identical blocks. It reads caller-owned buffers without preloading a generated batch; the caller and generator remain responsible for their own memory use. The simulator models a single worker and returns decisions; it does not run a fallback job or protect real hardware.

## Search immutable data with a bounded cache

`gpu_bridge/compute/resident.py` is an opt-in OpenCL experiment on a CPU, not a physical VRAM backend. It uses [PoCL](https://portablecl.org/) through PyOpenCL. One worker owns the queue and cache. The original bytes or files remain authoritative. No directory is scanned implicitly.

```python
from gpu_bridge.compute.resident import Search, PoCL

worker = Search(PoCL())  # isolated CPU lab only
try:
    # Inject low pressure for a synthetic test, not a live system reading.
    assert worker.count(b"ababa", b"aba", psi=0) == 2
finally:
    worker.clear()
```

`worker.files(paths, pattern, psi=sample)` reads trusted immutable regular files in bounded chunks and returns overlapping byte-match counts in file order. Patterns are 1–32 bytes. Matches can span reads but never cross files. Metadata checks detect common edits, not atomic snapshots.

`pressure(text)` parses a supplied memory PSI sample. Missing, invalid or high pressure selects native search and releases cache entries. The 10% cutoff is an experimental policy, not a tuned threshold. The cache retains up to 1,024 content-keyed blocks and reserves space for query and output buffers within a 16 MiB application buffer ceiling. This excludes driver allocations and host memory. On a runtime error the worker disables the device and retries the current window on CPU if time remains. Deadlines are cooperative, not a way to interrupt a hung driver. Initialization errors propagate to the caller.

## Supervised batch experiment

`gpu_bridge/compute/candidate.py` compares up to 16 patterns in one OpenCL launch per block. If up to 1,024 blocks fit without deduplication alongside one result row, grouped readbacks shrink as needed to keep those blocks reusable. Native search remains the default. The isolated trial verifies results, bounds worker lifetime and rejects stale samples. The optional Linux lab adapter requires explicit approval and matching device telemetry. It accepts a GPU result only after a CPU comparison and a clean worker exit within the deadline. See the [rehearsal and rollback guide](docs/trial.md) for the benchmark scope and requirements for a separate hardware lab.

The [controlled local check](docs/trial.md#controlled-local-check) allows one owner-approved synthetic trial on a nonproduction Linux host. It does not enable automatic GPU routing or qualify a device.

## Development

Use the manual CPU workflow on an approved hosted runner. The full suite requires the PoCL CPU runtime, PyOpenCL and NumPy. With only the PoCL ICD visible, the test command is:

```sh
python3 -B -m unittest discover -s tests -t . -v -p 'test_*.py'
```

The tests check byte-level correctness and simulated failures without opening a GPU. Synthetic timings include native search, fresh uploads and warm reuse on the same CPU. They do not establish hardware compatibility or performance. The optional compute dependencies are listed in `requirements.in`, with pinned distributions in `requirements.txt`. Installing them does not enable GPU execution.

See the [validation protocol](docs/validation.md) for correctness cases and the [design plan](docs/plan.md) for failure handling and performance criteria. When proposing a workload, include a CPU baseline, the data that would cross the device boundary, and how to recover if the device becomes unavailable.

## Related work and credits

The experiment uses [NumPy](https://github.com/numpy/numpy) for input generation and the CPU reference, and [PyOpenCL](https://github.com/inducer/pyopencl) for OpenCL operations. [Mesa Rusticl](https://docs.mesa3d.org/rusticl.html) is an external runtime, not bundled with this project.

The [comparison of existing projects](docs/research.md) explains why we are exploring application-level offload rather than system swap or a mounted filesystem. Thanks to the maintainers of [vswap](https://github.com/aedalzotto/vswap), [vramblk](https://github.com/theblazehen/vramblk), [vramfs](https://github.com/Overv/vramfs), [nbd-vram](https://github.com/c0deJedi/nbd-vram), [StarPU](https://starpu.gitlabpages.inria.fr/features.html) and [XSched](https://github.com/XpuOS/xsched) for their work. These are research references, not dependencies.

## License

No open-source license has been granted for GPU Bridge. Third-party projects retain their own licenses.
