# GPU Bridge architecture

GPU Bridge is a Python package with a command-line interface and a Node.js adapter. It runs from a checkout. The default path needs neither a background service nor a GPU. Applications choose which operations to submit.

```mermaid
flowchart TD
    client[Application or agent tool] --> api[Python API or CLI]
    client --> node[Node.js adapter]
    node --> local[Local log search]
    node --> session[Optional shared session]
    api --> session
    api --> route[Validate and select route]
    session --> route
    route --> cpu[Native CPU result]
    route --> gate{Eligible and authorized?}
    gate -->|No| cpu
    gate -->|Yes| worker[Supervised OpenCL worker]
    worker --> check[Compare with CPU reference]
    cpu --> check
    check -->|Match| result[Verified result]
    check -->|Mismatch| fallback[CPU fallback or explicit error]
    worker -->|Fault or timeout| fallback
```

This is the application routing model, not a single call stack. Direct CPU operations do not start a worker. A CPU OpenCL rehearsal does not qualify a physical GPU. Strict lab checks report failure rather than treating fallback as a successful trial.

## Repository layout

```text
gpu-bridge                 Executable checkout launcher
gpu_bridge/                Python package
  __main__.py              python3 -m gpu_bridge
  cli.py                   Command registration and dispatch
  api/                     Application calls, streaming and job adapters
  routing/                 Batching, native references and qualification reports
  sessions/                Unix socket protocol, admission and worker supervision
  compute/                 Search and image operations, OpenCL engines
  devices/                 Inventory, telemetry, safety guards and lab bindings
  memory/                  Recoverable storage, eviction and DRM accounting
  tools/                   Activity sampling and offline reports
  bench/                   Python fixtures and single-search experiment
node/                      CommonJS search adapter and build reporter
tests/                     Python contracts and Node integration assertions
benchmarks/                Hosted comparisons and synthetic Node inputs
docs/                      Design, safety rules and measurement protocols
.github/workflows/         Manual hosted CPU checks
```

## Following a request

- **One application:** Start with [Bridge](../gpu_bridge/api/bridge.py) for cached searches or [the router](../gpu_bridge/routing/warm.py) for groups of jobs. The [OpenCL engine](../gpu_bridge/compute/warm_cl.py) handles supported batches. Keep native reference behavior independent of device results.
- **Several trusted tools:** The [session](../gpu_bridge/sessions/shared.py) accepts bounded messages over a local socket. [Protocol checks](../gpu_bridge/sessions/shared_protocol.py) and [worker supervision](../gpu_bridge/sessions/shared_worker.py) are separate. A session is not a sandbox. Do not share its socket across trust boundaries. See [shared sessions](shared.md).
- **Repeated data:** A Node [prepared log](../node/build-log.cjs) is a local snapshot. The experimental Python [memory pool](../gpu_bridge/memory/memory_pool.py) is separate. Callers must be able to restore evicted bytes. [DRM accounting](../gpu_bridge/memory/residency.py) observes a client, not individual buffers. See [cache limits](cache.md).
- **Physical devices:** Keep device selection and safety decisions in [devices](../gpu_bridge/devices/). An application request cannot grant lab approval. Follow the [trial rules](trial.md) and [qualification criteria](qualification.md).

## Updating an existing checkout

Run commands from the repository root in an approved environment. `./gpu-bridge` and `python3 -m gpu_bridge` use the same CLI. The root `bridge.py`, `build-log.cjs` and `build-report.cjs` forward to the package and Node adapter for compatibility. New code should use the paths below. Other former top-level Python modules moved; update imports and script invocations.

| Previous | Current |
| --- | --- |
| `from bridge import Bridge` | `from gpu_bridge.api.bridge import Bridge` |
| `from rgba import compare_batch` | `from gpu_bridge.compute.rgba import compare_batch` |
| `from resident import Search, PoCL` | `from gpu_bridge.compute.resident import Search, PoCL` |
| `python3 logscan.py warning` | `python3 -m gpu_bridge.api.logscan warning` |
| `python3 warm_io.py` | `python3 -m gpu_bridge.routing.warm_io` |
| `require('./build-log.cjs')` | `require('./node/build-log.cjs')` |

## Adding an operation

Define the CPU behavior and input bounds first. Add adapter and protocol checks wherever the operation is exposed. Keep optional device imports lazy and leave physical routing disabled without qualification. Cover invalid input, CPU equivalence and failure handling in `tests/`. Keep timing comparisons in `benchmarks/`, outside default test discovery. Follow [development boundaries](../AGENTS.md) before running anything.
