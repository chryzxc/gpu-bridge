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
