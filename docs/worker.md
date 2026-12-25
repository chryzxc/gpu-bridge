# CPU worker protocol

Use only synthetic, non-sensitive data in an approved disposable lab. Launch `./gpu-bridge worker` with private stdin and stdout pipes. The parent owns its lifetime. Write UTF-8 JSON, flush, and read one newline-terminated response before sending the next request. Close stdin and wait for exit. Set a parent deadline; the worker can wait indefinitely for input. There is no socket, automatic restart, boot integration, persistent job log or hardware access.

| Request | Response |
| --- | --- |
| `{"jobs":[["aaa",["aa"]]]}` | `{"counts":[[2]]}` (overlapping UTF-8 byte matches) |
| `{"stats":true}` | Process counters and timing, without input text |
| `{"dashboard":true}` | `dashboard` string with a text view of the same worker |

## Scheduling

One request holds 1–16 jobs, each with nonempty text and 1–16 patterns of 1–32 bytes. Validate the whole batch before searching. Group identical text and ordered patterns, then run the smallest estimated jobs first (input bytes times pattern count, stable on ties). This is a heuristic, not a measured speedup. Each unique job uses native CPU search with the ordinary per-search deadline. Return results in submission order only after the entire batch succeeds. Reuse never crosses a batch boundary. The worker does not accept device settings, file paths as operations or executable code.

Malformed input returns `invalid request`. An execution timeout or runtime error returns `search failed`, without partial counts. An input line over 65,536 bytes including its newline returns `request too large` and exits with code 2. The parent should not retry a failed search automatically. Native and reuse counters include completed work in failed batches. Last batch duration includes scheduling and search, not parsing or output. Peak RAM is the Linux process high-water mark; CPU time is cumulative process time. Neither measures host-wide utilization.

## Hardware boundary

Standalone `dashboard` accepts 1–60 samples at one-second intervals. Only explicit `--approved-lab` permits a single-device VRAM snapshot per sample. Missing or ambiguous telemetry is unavailable, never zero. Worker dashboards never probe. GPU job counts remain zero because the worker has no physical dispatch path.

`detect --approved-lab --details` counts the first applicable reason per visible entry: duplicate PCI identity, shared or unknown memory, missing driver, missing unique monitoring provider, or insufficient or inconsistent single-allocation capacity for 16 MiB. Remaining candidates still require explicit slot approval, live telemetry, a supervisor and independent [hardware qualification](trial.md). No access decision follows from these counts.
