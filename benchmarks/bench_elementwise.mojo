"""Elementwise and strided-add benchmarks (Step 15).

Workloads (matching ``bench_numpy_oracle.py``):

* contiguous ``float64`` / ``float32`` add, multiply, sqrt, exp at
  N = 1,000 / 100,000 / 1,000,000,
* scalar broadcast ``a + 2.5`` at N = 1,000,000 float64,
* strided transpose addition ``a + a.T`` for 512x512 and 1024x1024 float64.

Each timed helper returns a checksum, so the result buffer is allocated,
filled and released entirely inside the measured region.  Build with::

    mojo build -O3 -I src benchmarks/bench_elementwise.mojo \
        -o build/bench_elementwise
"""

from std.collections import List

from bench_common import Samples, now_ns, repeat_count, WARMUP_ITERS
from mojito.array import NDArray, full
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.ufunc import add, exp, multiply, sqrt


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F32 = DTypeDesc(DTypeCode.FLOAT32)


# ---------------------------------------------------------------------------
# Timed helpers (one public API call + checksum; result dies before return)
# ---------------------------------------------------------------------------


def _add_f64(a: NDArray, b: NDArray) raises -> Float64:
    var result = add(a, b)
    return Float64(result.item_as[DType.float64](0))


def _mul_f64(a: NDArray, b: NDArray) raises -> Float64:
    var result = multiply(a, b)
    return Float64(result.item_as[DType.float64](0))


def _sqrt_f64(a: NDArray) raises -> Float64:
    var result = sqrt(a)
    return Float64(result.item_as[DType.float64](0))


def _exp_f64(a: NDArray) raises -> Float64:
    var result = exp(a)
    return Float64(result.item_as[DType.float64](0))


def _add_f32(a: NDArray, b: NDArray) raises -> Float64:
    var result = add(a, b)
    return Float64(result.item_as[DType.float32](0))


def _mul_f32(a: NDArray, b: NDArray) raises -> Float64:
    var result = multiply(a, b)
    return Float64(result.item_as[DType.float32](0))


def _sqrt_f32(a: NDArray) raises -> Float64:
    var result = sqrt(a)
    return Float64(result.item_as[DType.float32](0))


def _exp_f32(a: NDArray) raises -> Float64:
    var result = exp(a)
    return Float64(result.item_as[DType.float32](0))


def _transpose_add_f64(a: NDArray) raises -> Float64:
    var result = add(a, a.T)
    return Float64(result.item_as[DType.float64](0, 0))


# ---------------------------------------------------------------------------
# Binary/unary harness loops
# ---------------------------------------------------------------------------


def bench_binary_f64(name: String, a: NDArray, b: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _add_f64(a, b)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _add_f64(a, b)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def bench_mul_f64(name: String, a: NDArray, b: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _mul_f64(a, b)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _mul_f64(a, b)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def bench_unary_f64(name: String, a: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _sqrt_f64(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _sqrt_f64(a)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def bench_exp_f64(name: String, a: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _exp_f64(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _exp_f64(a)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def bench_binary_f32(name: String, a: NDArray, b: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _add_f32(a, b)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _add_f32(a, b)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def bench_mul_f32(name: String, a: NDArray, b: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _mul_f32(a, b)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _mul_f32(a, b)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def bench_unary_f32(name: String, a: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _sqrt_f32(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _sqrt_f32(a)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def bench_exp_f32(name: String, a: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _exp_f32(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _exp_f32(a)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


def bench_transpose_add(name: String, a: NDArray, iters: Int) raises:
    var samples = Samples(name)
    for _ in range(WARMUP_ITERS):
        var sink = _transpose_add_f64(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var sink = _transpose_add_f64(a)
        var t1 = now_ns()
        samples.add(t1 - t0, sink)
    samples.report()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() raises:
    for n in [1000, 100000, 1000000]:
        var shape = List[Int](length=1, fill=n)
        var a = full(shape, Float64(1.25), F64)
        var b = full(shape, Float64(0.75), F64)
        var iters = repeat_count(n)
        bench_binary_f64(String("elementwise.add.f64.", n), a, b, iters)
        bench_mul_f64(String("elementwise.mul.f64.", n), a, b, iters)
        bench_unary_f64(String("elementwise.sqrt.f64.", n), a, iters)
        bench_exp_f64(String("elementwise.exp.f64.", n), a, iters)

    for n in [1000, 100000, 1000000]:
        var shape = List[Int](length=1, fill=n)
        var a = full(shape, Float64(1.25), F32)
        var b = full(shape, Float64(0.75), F32)
        var iters = repeat_count(n)
        bench_binary_f32(String("elementwise.add.f32.", n), a, b, iters)
        bench_mul_f32(String("elementwise.mul.f32.", n), a, b, iters)
        bench_unary_f32(String("elementwise.sqrt.f32.", n), a, iters)
        bench_exp_f32(String("elementwise.exp.f32.", n), a, iters)

    var scalar_shape = List[Int](length=1, fill=1000000)
    var scalar_a = full(scalar_shape, Float64(1.25), F64)
    var scalar_b = full(List[Int](), Float64(2.5), F64)
    bench_binary_f64(
        "elementwise.scalar_add.f64.1000000",
        scalar_a,
        scalar_b,
        repeat_count(1000000),
    )

    for side in [512, 1024]:
        var square = List[Int](length=2, fill=side)
        var base = full(square, Float64(1.25), F64)
        bench_transpose_add(
            String("strided.transpose_add.f64.", side), base, 21
        )
