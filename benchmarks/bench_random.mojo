"""Random number generation benchmark suite (Mojito v1.2.0), matching ``bench_numpy_oracle.py``.

Measures single-threaded AVX2 performance across ``N = 64 .. 1,048,576`` for
``random``, ``uniform``, ``standard_normal``, ``integers``, ``shuffle``,
``gamma``, and ``poisson`` on ``PCG64`` and ``Philox``.

Build with::

    mojo build -O3 -I src -I benchmarks benchmarks/bench_random.mojo \
        -o build/bench_random
"""

from std.collections import List
from std.math import abs

from bench_common import Samples, WARMUP_ITERS, now_ns, repeat_count
from mojito import arange
from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random import Generator, PCG64, Philox


comptime RAND_TOL = 1e-11
"""Relative tolerance for summed floating-point checksums (bit-exact elements, different sum tree)."""


def _sum_abs_f64(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_bitcast[Float64]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        acc += abs(p.unsafe_load(i))
    _ = a.size()
    return acc


def _sum_abs_f32(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_bitcast[Float32]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        acc += abs(Float64(p.unsafe_load(i)))
    _ = a.size()
    return acc


def _sum_i64(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_bitcast[Int64]()
    var n = a.size()
    var acc = Int64(0)
    for i in range(n):
        acc += p.unsafe_load(i)
    _ = a.size()
    return Float64(acc)


def _sum_i32(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_bitcast[Int32]()
    var n = a.size()
    var acc = Int64(0)
    for i in range(n):
        acc += Int64(p.unsafe_load(i))
    _ = a.size()
    return Float64(acc)


def _weighted_pos_i64(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_bitcast[Int64]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        acc += Float64(p.unsafe_load(i)) * Float64((i & 255) + 1)
    _ = a.size()
    return acc


def _weighted_pos_f64(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_bitcast[Float64]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        acc += p.unsafe_load(i) * Float64((i & 255) + 1)
    _ = a.size()
    return acc


def _mk_gen(use_philox: Bool) raises -> Generator:
    if use_philox:
        return Generator(Philox(42))
    return Generator(PCG64(42))


def bench_random_fill(
    name: String, use_philox: Bool, is_f32: Bool, n: Int, iters: Int
) raises:
    var rng = _mk_gen(use_philox)
    var dt = DTypeDesc(DTypeCode.FLOAT32) if is_f32 else DTypeDesc(
        DTypeCode.FLOAT64
    )
    var samples = Samples(name, RAND_TOL)
    for _ in range(WARMUP_ITERS):
        var sink = rng.random(n, dt)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var res = rng.random(n, dt)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_abs_f32(res) if is_f32 else _sum_abs_f64(res))
    samples.report()


def bench_uniform(name: String, n: Int, iters: Int) raises:
    var rng = Generator(PCG64(42))
    var samples = Samples(name, RAND_TOL)
    for _ in range(WARMUP_ITERS):
        var sink = rng.uniform(-2.5, 7.5, n)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var res = rng.uniform(-2.5, 7.5, n)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_abs_f64(res))
    samples.report()


def bench_standard_normal(
    name: String, use_philox: Bool, is_f32: Bool, n: Int, iters: Int
) raises:
    var rng = _mk_gen(use_philox)
    var dt = DTypeDesc(DTypeCode.FLOAT32) if is_f32 else DTypeDesc(
        DTypeCode.FLOAT64
    )
    var samples = Samples(name, RAND_TOL)
    for _ in range(WARMUP_ITERS):
        var sink = rng.standard_normal(n, dt)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var res = rng.standard_normal(n, dt)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_abs_f32(res) if is_f32 else _sum_abs_f64(res))
    samples.report()


def bench_integers(
    name: String, hi: Int, is_i32: Bool, n: Int, iters: Int
) raises:
    var rng = Generator(PCG64(42))
    var dt = DTypeDesc(DTypeCode.INT32) if is_i32 else DTypeDesc(
        DTypeCode.INT64
    )
    var samples = Samples(name, RAND_TOL)
    for _ in range(WARMUP_ITERS):
        var sink = rng.integers(0, hi, n, dt)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var res = rng.integers(0, hi, n, dt)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_i32(res) if is_i32 else _sum_i64(res))
    samples.report()


def bench_shuffle(name: String, is_f64: Bool, n: Int, iters: Int) raises:
    var rng = Generator(PCG64(42))
    var dt = DTypeDesc(DTypeCode.FLOAT64) if is_f64 else DTypeDesc(
        DTypeCode.INT64
    )
    var arr = arange(0, n, 1, dt)
    var samples = Samples(name, RAND_TOL)
    for _ in range(WARMUP_ITERS):
        rng.shuffle(arr)
    for _ in range(iters):
        var t0 = now_ns()
        rng.shuffle(arr)
        var t1 = now_ns()
        samples.add(
            t1 - t0,
            _weighted_pos_f64(arr) if is_f64 else _weighted_pos_i64(arr),
        )
    samples.report()


def bench_gamma(name: String, n: Int, iters: Int) raises:
    var rng = Generator(PCG64(42))
    var samples = Samples(name, RAND_TOL)
    for _ in range(WARMUP_ITERS):
        var sink = rng.gamma(2.5, 1.0, n)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var res = rng.gamma(2.5, 1.0, n)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_abs_f64(res))
    samples.report()


def bench_poisson(name: String, n: Int, iters: Int) raises:
    var rng = Generator(PCG64(42))
    var samples = Samples(name, RAND_TOL)
    for _ in range(WARMUP_ITERS):
        var sink = rng.poisson(25.0, n)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var res = rng.poisson(25.0, n)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_i64(res))
    samples.report()


def main() raises:
    var full_sizes: List[Int] = [
        64,
        256,
        1024,
        4096,
        16384,
        65536,
        262144,
        1048576,
    ]
    var quad_sizes: List[Int] = [64, 1024, 65536, 1048576]
    var big_sizes: List[Int] = [65536, 1048576]

    for i in range(len(full_sizes)):
        var n = full_sizes[i]
        var iters = repeat_count(n)
        bench_random_fill(
            String("random.random.pcg64.f64.", n), False, False, n, iters
        )
        bench_random_fill(
            String("random.random.pcg64.f32.", n), False, True, n, iters
        )
        bench_random_fill(
            String("random.random.philox.f64.", n), True, False, n, iters
        )
        bench_random_fill(
            String("random.random.philox.f32.", n), True, True, n, iters
        )

    for i in range(len(quad_sizes)):
        var n = quad_sizes[i]
        bench_uniform(
            String("random.uniform.pcg64.f64.", n), n, repeat_count(n)
        )

    for i in range(len(full_sizes)):
        var n = full_sizes[i]
        var iters = repeat_count(n)
        bench_standard_normal(
            String("random.standard_normal.pcg64.f64.", n),
            False,
            False,
            n,
            iters,
        )
        bench_standard_normal(
            String("random.standard_normal.pcg64.f32.", n),
            False,
            True,
            n,
            iters,
        )
        bench_standard_normal(
            String("random.standard_normal.philox.f64.", n),
            True,
            False,
            n,
            iters,
        )

    for i in range(len(quad_sizes)):
        var n = quad_sizes[i]
        var iters = repeat_count(n)
        bench_integers(
            String("random.integers.pcg64.i64.", n), 1000, False, n, iters
        )
        bench_integers(
            String("random.integers.pcg64.i32.", n), 1000, True, n, iters
        )
        bench_integers(
            String("random.integers.pcg64.i64_pow2.", n), 1024, False, n, iters
        )

    for i in range(len(quad_sizes)):
        var n = quad_sizes[i]
        var iters = repeat_count(n)
        bench_shuffle(String("random.shuffle.pcg64.i64.", n), False, n, iters)
        bench_shuffle(String("random.shuffle.pcg64.f64.", n), True, n, iters)

    for i in range(len(big_sizes)):
        var n = big_sizes[i]
        var iters = repeat_count(n)
        bench_gamma(String("random.gamma.pcg64.2_5.", n), n, iters)
        bench_poisson(String("random.poisson.pcg64.25.", n), n, iters)
