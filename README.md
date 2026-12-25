# GPU Bridge

GPU Bridge is an experimental Python project for deciding when a Linux application should move work or reusable data to a GPU. It starts with a practical question: **does the application finish sooner or use less system memory after paying for data transfers?**

The current prototype reads video memory counters and contains a gated OpenCL experiment. It is not a drop-in RAM expansion, a system scheduler, or a production cache. GPU execution is disabled by default and no device profiles are enabled.

## Application search

GPU Bridge only handles work an application explicitly submits. It does not redirect Linux processes. In the approved CPU lab:

```python
from bridge import Bridge

bridge = Bridge(mode="auto")
bridge.cache("sample", b"ababa")
assert bridge.search("sample", (b"aba", b"ba")) == [2, 2]
assert bridge.route == "native"
```

The named store holds host bytes. See [routing and calibration](docs/routing.md) for the isolated CPU experiment and opt-in device inventory. These are not hardware qualification results.

The [volatile object cache](docs/cache.md) is a separate worker component. The [Sysman reader](docs/intel.md) is an experimental telemetry interface, not a hardware support claim.

## Quick start

On an explicitly approved disposable Linux lab machine, run this read-only diagnostic:

```sh
python3 probe.py
```

It reports `total_mib` and `free_mib` for exactly one recognized graphics controller. A snapshot is not a reservation. The probe stops rather than guessing between devices. It does not launch a kernel. The old `--exercise` path is disabled; lab computation requires a supervisor.

## Hardware abstraction

The application works with byte counts and temperatures, not GPU model names. A trusted provider reads telemetry for a PCI address; a separate OpenCL worker must independently match that address and vendor. A new monitor does not require changes to search, caching or recovery. See the [provider contract](docs/trial.md#telemetry-providers) for dependencies and limits.

Discovery is not approval. Native execution remains the default. No physical device is qualified, and shared memory is not counted as spare VRAM.

## How offloading would work

Consider comparing a batch of images against one reference. A CPU implementation can stream the images one at a time. A GPU implementation could upload the reference once, reuse it for each comparison, and return just the count of changed pixels. That only helps if the saved work outweighs setup, copying and synchronization.

| Capability | Status |
| --- | --- |
| Read video memory usage | Implemented in `probe.py` |
| Compare a synthetic OpenCL operation with a CPU result | Experimental code; execution gated |
| Count changed pixels in RGBA8 batches | CPU implementation in `rgba.py`; [evaluation protocol](docs/validation.md) |
| Model admission, cancellation, deadlines and device loss | CPU-only model in `simulation.py`; no hardware access |
| Cache disposable objects and recover from device loss | [Design](docs/plan.md) |

Applications would opt in to specific operations. GPU Bridge will not move arbitrary processes, modify swap, or keep the only copy of important data in video memory.

## Compare images on the CPU

Each image is a `(width, height, bytes)` tuple with tightly packed RGBA8 pixels. Pass an iterable of 1–32 equally sized candidates. Each image is limited to 16,777,216 pixels. A change in any channel counts once, even if the pixel is transparent. Invalid inputs raise `ValueError`; no partial results are returned, although earlier candidates may already have been compared.

```python
from rgba import compare_batch

reference = (1, 1, bytes([0, 0, 0, 255]))
changed = (1, 1, bytes([255, 255, 255, 255]))
print(compare_batch(reference, [reference, changed]))  # [0, 1]
```

The comparison skips identical blocks. It reads caller-owned buffers without preloading a generated batch; the caller and generator remain responsible for their own memory use. The simulator models a single worker and returns decisions; it does not run a fallback job or protect real hardware.

## Search immutable data with a bounded cache

`resident.py` is an opt-in OpenCL experiment on a CPU, not a physical VRAM backend. It uses [PoCL](https://portablecl.org/) through PyOpenCL. One worker owns the queue and cache. The original bytes or files remain authoritative. No directory is scanned implicitly.

```python
from resident import Search, PoCL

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

`candidate.py` compares up to 16 patterns in one OpenCL launch per block. Native search remains the default. The isolated trial verifies results, bounds worker lifetime and rejects stale samples. Only CPU OpenCL has been exercised. The optional Linux lab adapter requires explicit approval and matching device telemetry; physical GPU operation remains unverified. See the [rehearsal and rollback guide](docs/trial.md) for the benchmark scope and requirements for a separate hardware lab.

## Development

Use the manual CPU workflow on an approved hosted runner. The full suite requires the PoCL CPU runtime, PyOpenCL and NumPy. With only the PoCL ICD visible, the test command is:

```sh
python3 -B -m unittest discover -v -p 'test_*.py'
```

The tests check byte-level correctness and simulated failures without opening a GPU. Synthetic timings include native search, fresh uploads and warm reuse on the same CPU. They do not establish hardware compatibility or performance. The optional compute dependencies are listed in `requirements.in`, with pinned distributions in `requirements.txt`. Installing them does not enable GPU execution.

See the [validation protocol](docs/validation.md) for correctness cases and the [design plan](docs/plan.md) for failure handling and performance criteria. When proposing a workload, include a CPU baseline, the data that would cross the device boundary, and how to recover if the device becomes unavailable.

## Related work and credits

The experiment uses [NumPy](https://github.com/numpy/numpy) for input generation and the CPU reference, and [PyOpenCL](https://github.com/inducer/pyopencl) for OpenCL operations. [Mesa Rusticl](https://docs.mesa3d.org/rusticl.html) is an external runtime, not bundled with this project.

The [comparison of existing projects](docs/research.md) explains why we are exploring application-level offload rather than system swap or a mounted filesystem. Thanks to the maintainers of [vswap](https://github.com/aedalzotto/vswap), [vramblk](https://github.com/theblazehen/vramblk), [vramfs](https://github.com/Overv/vramfs), [nbd-vram](https://github.com/c0deJedi/nbd-vram), [StarPU](https://starpu.gitlabpages.inria.fr/features.html) and [XSched](https://github.com/XpuOS/xsched) for their work. These are research references, not dependencies.

## License

No open-source license has been granted for GPU Bridge. Third-party projects retain their own licenses.
