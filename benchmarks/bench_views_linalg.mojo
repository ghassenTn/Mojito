"""View-creation and matrix-multiplication benchmarks (Step 15).

Workloads (matching ``bench_numpy_oracle.py``):

* zero-copy view creation over 100,000 iterations on a 1024x1024 float64
  array: ``a.T``, ``a[1::2, ::-1]`` and ``a.reshape((1024*1024,))``,
* ``matmul`` for 128x128 and 256x256, float64 and float32.

View samples are reported per operation (total loop time / iterations).
Matmul is pure-Mojo (no BLAS) as scoped in Step 14; the oracle uses NumPy's
OpenBLAS build and the comparison is documented as such.

Build with::

    mojo build -O3 -I src benchmarks/bench_views_linalg.mojo \
        -o build/bench_views_linalg
"""

from std.collections import List

from bench_common import Samples, now_ns, WARMUP_ITERS
from mojito.array import NDArray, full
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.indexing import IndexSpec, SliceSpec
from mojito.linalg import matmul


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F32 = DTypeDesc(DTypeCode.FLOAT32)
comptime VIEW_ITERS = 100000


def _transpose_loop(a: NDArray, reps: Int) raises -> Int:
    var sink = 0
    for _ in range(reps):
        var view = a.transpose()
        sink += view.size() + view.offset()
    return sink


def _slice_loop(
    a: NDArray, imm specs: List[IndexSpec], reps: Int
) raises -> Int:
    var sink = 0
    for _ in range(reps):
        var view = a.get_view(specs)
        sink += view.size() + view.offset()
    return sink


def _reshape_loop(a: NDArray, imm shape: List[Int], reps: Int) raises -> Int:
    var sink = 0
    for _ in range(reps):
        var view = a.reshape(shape)
        sink += view.size() + view.offset()
    return sink


def _matmul_f64(a: NDArray, b: NDArray) raises -> Float64:
    var result = matmul(a, b)
    return Float64(result.item_as[DType.float64](0, 0))


def _matmul_f32(a: NDArray, b: NDArray) raises -> Float64:
    var result = matmul(a, b)
    return Float64(result.item_as[DType.float32](0, 0))


def bench_view(
    name: String,
    a: NDArray,
    kind: Int,
    imm specs: List[IndexSpec],
    imm shape: List[Int],
) raises:
    var samples = Samples(name)
    for _ in range(3):
        var sink: Int
        if kind == 0:
            sink = _transpose_loop(a, VIEW_ITERS)
        elif kind == 1:
            sink = _slice_loop(a, specs, VIEW_ITERS)
        else:
            sink = _reshape_loop(a, shape, VIEW_ITERS)
        _ = sink
    for _ in range(7):
        var t0 = now_ns()
        var sink: Int
        if kind == 0:
            sink = _transpose_loop(a, VIEW_ITERS)
        elif kind == 1:
            sink = _slice_loop(a, specs, VIEW_ITERS)
        else:
            sink = _reshape_loop(a, shape, VIEW_ITERS)
        var t1 = now_ns()
        samples.add((t1 - t0) // VIEW_ITERS, Float64(sink % 1000))
    samples.report()


def bench_matmul(
    name: String, a: NDArray, b: NDArray, is_f32: Bool, iters: Int
) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink: Float64
        if is_f32:
            sink = _matmul_f32(a, b)
        else:
            sink = _matmul_f64(a, b)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink: Float64
        if is_f32:
            sink = _matmul_f32(a, b)
        else:
            sink = _matmul_f64(a, b)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def main() raises:
    var a = full(List[Int](length=2, fill=1024), Float64(1.25), F64)
    var specs = List[IndexSpec]()
    specs.append(IndexSpec(SliceSpec(1, None, 2)))
    specs.append(IndexSpec(SliceSpec(None, None, -1)))
    var flat_shape = List[Int](length=1, fill=1024 * 1024)
    bench_view("view.transpose.f64.100000", a, 0, specs, flat_shape)
    bench_view("view.slice.f64.100000", a, 1, specs, flat_shape)
    bench_view("view.reshape.f64.100000", a, 2, specs, flat_shape)

    for side in [128, 256]:
        var shape = List[Int](length=2, fill=side)
        var m64a = full(shape, Float64(1.25), F64)
        var m64b = full(shape, Float64(0.75), F64)
        bench_matmul(String("linalg.matmul.f64.", side), m64a, m64b, False, 31)
        var m32a = full(shape, Float64(1.25), F32)
        var m32b = full(shape, Float64(0.75), F32)
        bench_matmul(String("linalg.matmul.f32.", side), m32a, m32b, True, 31)
