"""One context across calls. The owner must supervise physical sessions externally."""

from contextlib import ExitStack

from gpu_bridge.compute.candidate import Batch
from gpu_bridge.routing.warm import Job

PROGRAM = r"""
__kernel void pixels(__global const uchar4 *a,__global const uchar4 *b,
                     __global uint *out,uint count){
    uint i=get_global_id(0), n=0;
    for(uint j=i;j<count;j+=get_global_size(0)) n+=any(a[j]!=b[j]);
    out[i]=n;
}
__kernel void scale(__global const uchar4 *a,__global uchar4 *out,
                    uint w,uint h,uint x,uint y){
    uint i=get_global_id(0);
    out[i]=a[((i/x)*h/y)*w+(i%x)*w/x];
}
__kernel void total(__global const uchar *a,__global uint *out,uint count){
    uint i=get_global_id(0), n=0;
    for(uint j=i;j<count;j+=get_global_size(0)) n+=a[j];
    out[i]=n;
}
"""


class Engine:
    def __init__(self, device):
        self.device = device
        self.kernels = None
        self.search = None
        self.reference = None
        self.reference_data = None
        self.closed = False

    def _discard_reference(self):
        old = self.reference
        self.reference = self.reference_data = None
        if old is not None:
            old.release()

    def _reference(self, data):
        # Single-owner queue, blocking readback. Evict before allocating so
        # even a miss never retains two reference buffers on the device.
        if self.reference_data != data:
            self._discard_reference()
            self.reference = self.device.upload(data)
            self.reference_data = data
        return self.reference

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                if self.search is not None:
                    self.search.clear(strict=True)
            finally:
                try:
                    self._discard_reference()
                finally:
                    self.device.queue.finish()

    def run(self, jobs):
        if (
            self.closed
            or not 1 <= len(jobs) <= 4
            or any(type(j) is not Job for j in jobs)
        ):
            raise ValueError("invalid batch")
        results = []
        i = 0
        while i < len(jobs):
            first = jobs[i]
            if first.op != "search":
                results.append(self.one(first))
                i += 1
                continue
            # Only combine consecutive requests, keeping the kernel's key cap.
            stop = i + 1
            keys = dict.fromkeys(first.keys)
            while stop < len(jobs):
                nxt = jobs[stop]
                if nxt.op != "search" or nxt.data != first.data:
                    break
                union = keys | dict.fromkeys(nxt.keys)
                if len(union) > 16:
                    break
                keys = union
                stop += 1
            hits = self.one(Job("search", first.data, keys=tuple(keys)))
            by_key = dict(zip(keys, hits, strict=True))
            for job in jobs[i:stop]:
                results.append([by_key[key] for key in job.keys])
            i = stop
        return results

    def one(self, j):
        import numpy as np

        if self.closed:
            raise ValueError("closed engine")
        if j.op == "search":
            if self.search is None:
                self.search = Batch(self.device, budget=4 << 20, block=262144)
            return self.search.many(j.data, j.keys)
        d = self.device
        if self.kernels is None:
            program = d.cl.Program(d.ctx, PROGRAM).build()
            self.kernels = (program.pixels, program.scale, program.total)
        pixels, scale, total = self.kernels
        image = j.op == "resize"
        buf = np.empty(j.dims[2] * j.dims[3] if image else 256, dtype=np.uint32)
        with ExitStack() as stack:
            if j.op == "diff":
                a = self._reference(j.data)
            else:
                a = d.upload(j.data)
                stack.callback(a.release)
            out = d.cl.Buffer(d.ctx, d.cl.mem_flags.WRITE_ONLY, buf.nbytes)
            stack.callback(out.release)
            if image:
                scale(d.queue, buf.shape, None, a, out, *map(np.uint32, j.dims))
            elif j.op == "diff":
                b = d.upload(j.other)
                stack.callback(b.release)
                pixels(d.queue, buf.shape, None, a, b, out, np.uint32(len(j.data) // 4))
            elif j.op == "sum":
                total(d.queue, buf.shape, None, a, out, np.uint32(len(j.data)))
            else:
                raise ValueError("unsupported")
            d.cl.enqueue_copy(d.queue, buf, out, is_blocking=True)
        return buf.tobytes() if image else int(buf.sum())
