# On-demand CPU service

The [socket](../packaging/systemd/gpu-bridge.socket) and [service](../packaging/systemd/gpu-bridge.service) are **uninstalled user-unit templates**. They do not enable a service when the repository is cloned. Deployment needs separate approval. This worker cannot select OpenCL, a GPU or VRAM.

## How it works

1. The user socket manager owns a private Unix listener at `%t/gpu-bridge/queue`. The service expects the checkout at `%h/.local/share/gpu-bridge` and the system Python interpreter. Neither a root daemon nor a network port is required.
2. A trusted supervisor supplies `GPU_BRIDGE_SESSION=$XDG_RUNTIME_DIR/gpu-bridge/queue` only to participating clients. An eligible `gpu-bridge run` request connects to the socket. The socket manager starts the worker on demand. Unrelated applications are not intercepted.
3. The worker requires one inherited listening stream on descriptor 3, checks the activation PID and socket path, and runs only the native CPU backend. It accepts at most 256 connections over 60 seconds, with eight concurrent handlers. When the worker exits the manager retains the listener for the next request.
4. A client that cannot reach the service falls back locally. An expired client deadline does not cancel a request already accepted. A `stop` message ends the current worker, not the socket. Deactivation requires stopping the socket itself.

## Boundaries and observation

The service requests a 256 MiB memory cap, 24 tasks, one CPU worth of quota and a 75-second runtime ceiling. Resource controls depend on the host user manager and delegated controllers. These settings are not an isolation boundary. Any trusted client under the same account with socket access can submit work, request status or stop the worker. Do not share it between tenants.

Use the [existing session status and receipt fields](shared.md) to distinguish local CPU fallback from work done in the CPU service. A status query can itself activate a worker. Counters reset on each new worker. Neither a connection nor a completed request demonstrates acceleration.

[Hosted process tests](../tests/test_service.py) model descriptor handoff, reuse the listener across two workers, check request routing and exercise fallback. They do not install or start systemd units or validate host resource enforcement.

## Candidate: isolated lab socket worker

`python -m gpu_bridge.sessions.lab_service --backend gpu --device PCI_ADDRESS --approved-lab`
is a separate experimental entry point, not used by the service templates. It
requires the same inherited private listener and activation variables as the CPU
worker. The supervisor must provide an independent external five-second watchdog
covering the entire process and comply with every condition in [trial.md](trial.md).
The supervisor also passes a separate read-only pipe as descriptor 4, retaining
its write end. A byte, EOF or read failure cancels the session independently of
socket handler capacity. This cooperative cancellation channel does not replace
the external watchdog. Missing or invalid descriptor 4 prevents lab startup.
The flag records consent; it is not approval. Do not use the existing deployed
service or the controlled local check for this candidate. A separately approved
disposable lab, exact device binding and independent hardware qualification are
still required; no production integration or deployment is authorized here.

The lab router admits only supported non-shortcut jobs of at least 64 KiB,
subject to the existing per-session GPU budget and current pressure observations.
Missing, stale, idle or pressured observations select CPU. Pressure is checked
before selection, immediately before dispatch and after the result; the worker's
independent telemetry guard monitors temperature and device memory throughout.
These checks are cooperative, not a substitute for the external watchdog. A
post-start veto retires the worker, and mismatch, device fault or deadline returns
the CPU reference where possible. Each candidate output is compared exactly with
an independent CPU result before it can be returned; there is no unchecked
promotion. `route: verified` reports a matching candidate, while `route: cpu` and
the reason identify a veto or fallback. CPU verification is always performed;
no CPU savings or physical speedup is implied.
Pressure veto receipts mark `stage: pre-dispatch` and increment `vetoed`;
results discarded after dispatch use `reason: fallback`, the pressure reason
in `fallback`, and `stage: post-dispatch`, incrementing both `fallbacks` and
`discarded`. Counts refer to completed operations, not device batches.

For hosted CPU rehearsal only, select `--backend pocl --approved-lab` and omit
the device. It uses CPU OpenCL, not GPU pressure telemetry or physical evidence.
No unit file invokes either lab mode. A usable Python OpenCL binding and trusted
runtime are prerequisites in the separately authorized environment.
