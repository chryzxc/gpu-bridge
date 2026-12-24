# GPU Bridge

GPU Bridge is an experimental Python project for deciding when a Linux application should move work or reusable data to a GPU. It starts with a practical question: **does the application finish sooner or use less system memory after paying for data transfers?**

The current prototype reads video memory counters and contains a gated OpenCL experiment. It is not a drop-in RAM expansion, a system scheduler, or a production cache. GPU execution is disabled by default and no device profiles are enabled.

## Quick start

On an isolated Linux development machine with Python 3 and a graphics driver that exposes `mem_info_vram_total` and `mem_info_vram_used` through sysfs, run the following from the repository root:

```sh
python3 probe.py
```

The default command reads counters and prints JSON. It needs no third-party Python packages, does not launch a compute kernel, and does not change system settings.

| Field | Meaning |
| --- | --- |
| `total_mib` | Total video memory reported by the driver, in MiB |
| `free_mib` | Total minus reported usage at the time of the read, in MiB |

The probe expects exactly one matching counter set. If it finds none or more than one, it stops rather than guessing which device to use. Free memory is a snapshot, not a reservation or a guarantee that an allocation will succeed.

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

## Development

On an isolated CPU test runner, run the contract tests with the Python standard library:

```sh
python3 -B -m unittest discover -v -p 'test_*.py'
```

The tests check byte-level correctness and simulated failures without opening a GPU. Timings compare two CPU implementations on synthetic data. They do not establish hardware compatibility or performance. The optional compute dependencies are listed in `requirements.in`, with pinned distributions in `requirements.txt`. Installing them does not enable GPU execution.

See the [validation protocol](docs/validation.md) for correctness cases and the [design plan](docs/plan.md) for failure handling and performance criteria. When proposing a workload, include a CPU baseline, the data that would cross the device boundary, and how to recover if the device becomes unavailable.

## Related work and credits

The experiment uses [NumPy](https://github.com/numpy/numpy) for input generation and the CPU reference, and [PyOpenCL](https://github.com/inducer/pyopencl) for OpenCL operations. [Mesa Rusticl](https://docs.mesa3d.org/rusticl.html) is an external runtime, not bundled with this project.

The [comparison of existing projects](docs/research.md) explains why we are exploring application-level offload rather than system swap or a mounted filesystem. Thanks to the maintainers of [vswap](https://github.com/aedalzotto/vswap), [vramblk](https://github.com/theblazehen/vramblk), [vramfs](https://github.com/Overv/vramfs), [nbd-vram](https://github.com/c0deJedi/nbd-vram), [StarPU](https://starpu.gitlabpages.inria.fr/features.html) and [XSched](https://github.com/XpuOS/xsched) for their work. These are research references, not dependencies.

## License

No open-source license has been granted for GPU Bridge. Third-party projects retain their own licenses.
