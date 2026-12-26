"""One context across calls. The owner must supervise physical sessions externally."""

from contextlib import ExitStack

from candidate import Batch
from warm import Job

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
        program = device.cl.Program(device.ctx, PROGRAM).build()
        self.kernels = (program.pixels, program.scale, program.total)
        self.search = Batch(device, budget=4 << 20, block=262144)
        self.closed = False

    def close(self):
        if not self.closed:
            self.closed = True
            self.search.clear()
            self.device.queue.finish()

    def run(self, jobs):
        if (
            self.closed
            or not 1 <= len(jobs) <= 4
            or any(type(j) is not Job for j in jobs)
        ):
            raise ValueError("invalid batch")
        return [self.one(j) for j in jobs]

    def one(self, j):
        import numpy as np

        if j.op == "search":
            return self.search.many(j.data, j.keys)
        d = self.device
        pixels, scale, total = self.kernels
        image = j.op == "resize"
        buf = np.empty(j.dims[2] * j.dims[3] if image else 256, dtype=np.uint32)
        with ExitStack() as stack:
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
