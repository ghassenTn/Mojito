"""Sorting and partitioning benchmarks at N = 100,000 (v1.3.1).

Workloads (matching ``bench_numpy_oracle.py``):

* ``sort.quick.f64.100000``       — Introsort on 100k uniform float64
* ``sort.stable.f64.100000``      — Timsort on 100k uniform float64
* ``sort.heap.f64.100000``        — Heapsort on 100k uniform float64
* ``sort.quick.i64.100000``       — Introsort on 100k random int64
* ``sort.stable.f64_sorted.100000`` — Timsort on 100k pre-sorted float64 (O(n))
* ``sort.quick.f64_dup.100000``   — Introsort on 100k 16-value duplicates
* ``argsort.quick.f64.100000``    — Introsort argsort on 100k uniform float64
* ``argsort.stable.f64.100000``   — Timsort argsort on 100k uniform float64
* ``partition.f64.100000``        — Introselect median (kth=50000) on 100k float64
* ``argpartition.f64.100000``     — Introselect argpartition (kth=50000) on 100k float64

Build with::

    mojo build -O3 -I build -I benchmarks benchmarks/bench_sorting.mojo \
        -o build/bench_sorting
"""

from std.collections import List, Optional

from bench_common import Samples, now_ns
from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random import default_rng
from mojito.sorting import argpartition, argsort, partition, sort


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime I64 = DTypeDesc(DTypeCode.INT64)
comptime N = 100000
comptime WARM = 3
comptime ITERS = 11


def _ck_f64_sorted(r: NDArray) raises -> Float64:
    return (
        r.item(0).as_float64()
        + r.item(N // 4).as_float64()
        + r.item(N // 2).as_float64()
        + r.item(3 * N // 4).as_float64()
        + r.item(N - 1).as_float64()
    )


def _ck_i64_sorted(r: NDArray) raises -> Float64:
    return Float64(
        r.item(0).as_int64()
        + r.item(N // 4).as_int64()
        + r.item(N // 2).as_int64()
        + r.item(3 * N // 4).as_int64()
        + r.item(N - 1).as_int64()
    )


def _ck_f64_argsort(a: NDArray, idx: NDArray) raises -> Float64:
    var i0 = Int(idx.item(0).as_int64())
    var i1 = Int(idx.item(N // 2).as_int64())
    var i2 = Int(idx.item(N - 1).as_int64())
    return (
        a.item(i0).as_float64()
        + a.item(i1).as_float64()
        + a.item(i2).as_float64()
    )


def bench_sort_f64(name: String, a: NDArray, kind: String) raises:
    var samples = Samples(name, Optional[Float64](1e-12))
    var kopt = Optional[String](kind)
    for _ in range(WARM):
        var r = sort(a, Optional[Int](-1), kopt)
        _ = _ck_f64_sorted(r)
    for _ in range(ITERS):
        var t0 = now_ns()
        var r = sort(a, Optional[Int](-1), kopt)
        var t1 = now_ns()
        samples.add(t1 - t0, _ck_f64_sorted(r))
    samples.report()


def bench_sort_i64(name: String, a: NDArray, kind: String) raises:
    var samples = Samples(name, Optional[Float64](1e-12))
    var kopt = Optional[String](kind)
    for _ in range(WARM):
        var r = sort(a, Optional[Int](-1), kopt)
        _ = _ck_i64_sorted(r)
    for _ in range(ITERS):
        var t0 = now_ns()
        var r = sort(a, Optional[Int](-1), kopt)
        var t1 = now_ns()
        samples.add(t1 - t0, _ck_i64_sorted(r))
    samples.report()


def bench_argsort_f64(name: String, a: NDArray, kind: String) raises:
    var samples = Samples(name, Optional[Float64](1e-12))
    var kopt = Optional[String](kind)
    for _ in range(WARM):
        var r = argsort(a, Optional[Int](-1), kopt)
        _ = _ck_f64_argsort(a, r)
    for _ in range(ITERS):
        var t0 = now_ns()
        var r = argsort(a, Optional[Int](-1), kopt)
        var t1 = now_ns()
        samples.add(t1 - t0, _ck_f64_argsort(a, r))
    samples.report()


def bench_partition_f64(name: String, a: NDArray, kth: Int) raises:
    var samples = Samples(name, Optional[Float64](1e-12))
    for _ in range(WARM):
        var r = partition(a, kth)
        _ = r.item(kth).as_float64()
    for _ in range(ITERS):
        var t0 = now_ns()
        var r = partition(a, kth)
        var t1 = now_ns()
        samples.add(t1 - t0, r.item(kth).as_float64())
    samples.report()


def bench_argpartition_f64(name: String, a: NDArray, kth: Int) raises:
    var samples = Samples(name, Optional[Float64](1e-12))
    for _ in range(WARM):
        var r = argpartition(a, kth)
        var idx = Int(r.item(kth).as_int64())
        _ = a.item(idx).as_float64()
    for _ in range(ITERS):
        var t0 = now_ns()
        var r = argpartition(a, kth)
        var t1 = now_ns()
        var idx = Int(r.item(kth).as_int64())
        samples.add(t1 - t0, a.item(idx).as_float64())
    samples.report()


def main() raises:
    var rng = default_rng(42)
    var shape = List[Int](length=1, fill=N)
    var a_f64 = rng.random(Optional[List[Int]](shape.copy()), F64)
    var a_i64 = rng.integers(
        0, 1000000000, Optional[List[Int]](shape.copy()), I64
    )

    var a_sorted = empty(shape, F64)
    var sp = a_sorted.data_ptr().unsafe_bitcast[Float64]()
    for i in range(N):
        sp.unsafe_store(i, Float64(i) * 0.25)

    var a_dup = empty(shape, F64)
    var dp = a_dup.data_ptr().unsafe_bitcast[Float64]()
    for i in range(N):
        dp.unsafe_store(i, Float64((i * 37) % 16))

    bench_sort_f64("sort.quick.f64.100000", a_f64, "quicksort")
    bench_sort_f64("sort.stable.f64.100000", a_f64, "stable")
    bench_sort_f64("sort.heap.f64.100000", a_f64, "heapsort")
    bench_sort_i64("sort.quick.i64.100000", a_i64, "quicksort")
    bench_sort_f64("sort.stable.f64_sorted.100000", a_sorted, "stable")
    bench_sort_f64("sort.quick.f64_dup.100000", a_dup, "quicksort")
    bench_argsort_f64("argsort.quick.f64.100000", a_f64, "quicksort")
    bench_argsort_f64("argsort.stable.f64.100000", a_f64, "stable")
    bench_partition_f64("partition.f64.100000", a_f64, N // 2)
    bench_argpartition_f64("argpartition.f64.100000", a_f64, N // 2)
