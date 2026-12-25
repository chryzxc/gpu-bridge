# Intel discrete GPU monitoring (Linux)

The `0x8086` provider loads the system Level Zero loader (`libze_loader.so.1`)
only on a read. It requires standalone Sysman (`zesInit`, `zesDriverGet`,
`zesDeviceGet`) and the device properties extension. No Python vendor package
is required. Use only in an explicitly authorized, isolated environment.

Each read requires a unique PCI domain, bus, device and function match and a
discrete root GPU. System memory is ignored. Only one root device-local memory
module is accepted; tile counters are not combined. Total is `physicalSize`;
free is `zes_mem_state_t.free`, both in bytes. Unknown capacity is rejected,
not replaced by the deprecated allocatable `size` or an allocation limit.
Physical free memory does not guarantee an allocation will succeed.

Snapshots skip temperature entirely. Lab samples require a valid root GLOBAL
or GPU sensor and use the hottest such reading, rounded up to millidegrees
Celsius. Missing APIs, failed queries and ambiguous readings stop monitoring.
Synthetic tests do not establish hardware compatibility.

## ABI references

- Intel Corporation, oneAPI Level Zero (MIT), [Sysman declarations](https://github.com/oneapi-src/level-zero/blob/master/include/zes_api.h)
  and [embedded core properties](https://github.com/oneapi-src/level-zero/blob/master/include/ze_api.h).
- Intel [compute runtime Sysman device properties](https://github.com/intel/compute-runtime/blob/master/level_zero/sysman/source/api/global_operations/sysman_global_operations_imp.cpp)
  (extension flags are accumulated in caller-provided storage).