"""Reduction benchmarks (Step 15).

Workloads (matching ``bench_numpy_oracle.py``):

* contiguous ``sum`` / ``mean`` / ``max`` over N = 1,000,000 float64,
* ``axis=0`` ``sum`` over a 1024x1024 C-contiguous float64 array.

Build with::

    mojo build -O3 -I src benchmarks/bench_reduce.mojo -o build/bench_reduce
"""

from std.collections import List

from bench_common import Samples, now_ns, WARMUP_ITERS
from mojito.array import NDArray, full
from mojito.dtype import DTypeCode, DTypeDesc


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)


def _sum_all(a: NDArray) raises -> Float64:
    var result = a.sum()
    return Float64(result.item_as[DType.float64](0))


def _mean_all(a: NDArray) raises -> Float64:
    var result = a.mean()
    return Float64(result.item_as[DType.float64](0))


def _max_all(a: NDArray) raises -> Float64:
    var result = a.max()
    return Float64(result.item_as[DType.float64](0))


def _sum_axis0(a: NDArray) raises -> Float64:
    var result = a.sum(axis=0)
    return Float64(result.item_as[DType.float64](0))


def bench_reduce(name: String, a: NDArray, kind: Int, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink: Float64
        if kind == 0:
            sink = _sum_all(a)
        elif kind == 1:
            sink = _mean_all(a)
        elif kind == 2:
            sink = _max_all(a)
        else:
            sink = _sum_axis0(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink: Float64
        if kind == 0:
            sink = _sum_all(a)
        elif kind == 1:
            sink = _mean_all(a)
        elif kind == 2:
            sink = _max_all(a)
        else:
            sink = _sum_axis0(a)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def main() raises:
    var flat = full(List[Int](length=1, fill=1000000), Float64(1.25), F64)
    bench_reduce("reduce.sum.f64.1000000", flat, 0, 21)
    bench_reduce("reduce.mean.f64.1000000", flat, 1, 21)
    bench_reduce("reduce.max.f64.1000000", flat, 2, 21)

    var matrix = full(List[Int](length=2, fill=1024), Float64(1.25), F64)
    bench_reduce("reduce.sum_axis0.f64.1024", matrix, 3, 21)
