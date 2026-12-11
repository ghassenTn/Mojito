"""NumPy ``.npy``/``.npz`` I/O benchmark rows (v1.4.0, blueprint §5.7).

Rows:

    io.save.npy.f64.1048576
    io.load.npy.f64.1048576
    io.savez.f64.1048576x4
    io.load_npz.f64.1048576x4
    io.savez_compressed.f64.1048576x4
    io.load_npz_compressed.f64.1048576x4

Each measured region is one public call, including allocation.  Checksums are
exact sums of a few quantized elements (the payload values are exact binary
quarter-integers), so ``run_benchmarks.sh`` compares them without tolerance.

Build with::

    mojo build -O3 -I src -I build benchmarks/bench_io.mojo -o build/bench_io

Run from the repository root (``build/`` must exist for the scratch files).
"""

from std.collections import List

from bench_common import Samples, now_ns, repeat_count
from mojito import load, save, savez, savez_compressed
from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.memory import keep_alive


comptime N = 1048576
"""Elements per array (8 MiB of ``float64``)."""

comptime BUILD = "build/"


def _real(n: Int, base: Float64) raises -> NDArray:
    """Exact binary quarter-integers in ``[-3, 22] + base``."""
    var a = empty(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.FLOAT64))
    for i in range(n):
        a.set_item(Float64((i * 37) % 101) * 0.25 - 3.0 + base, i)
    return a^


def _array_checksum(a: NDArray) raises -> Float64:
    """First, middle, and last values (exact for the quantized input)."""
    var n = a.size()
    return (
        a.item(0).as_float64()
        + a.item(n // 2).as_float64()
        + a.item(n - 1).as_float64()
    )


def bench_save(name: String, path: String, a: NDArray, iters: Int) raises:
    """Measure one ``save`` call per sample."""
    var samples = Samples(name)
    for _ in range(5):
        save(path, a)
    for _ in range(iters):
        var start = now_ns()
        save(path, a)
        var stop = now_ns()
        samples.add(stop - start, _array_checksum(a))
    samples.report()


def bench_load(name: String, path: String, iters: Int) raises:
    """Measure one ``load`` call per sample."""
    var samples = Samples(name)
    for _ in range(5):
        var warm = load(path)
        keep_alive(warm)
    for _ in range(iters):
        var start = now_ns()
        var result = load(path)
        var a = result.array()
        var stop = now_ns()
        samples.add(stop - start, _array_checksum(a))
        keep_alive(result)
        keep_alive(a)
    samples.report()


def bench_savez(
    name: String,
    path: String,
    arrays: List[NDArray],
    compressed: Bool,
    iters: Int,
) raises:
    """Measure one ``savez``/``savez_compressed`` call per sample."""
    var samples = Samples(name)
    for _ in range(5):
        if compressed:
            savez_compressed(path, arrays)
        else:
            savez(path, arrays)
    var expected = _npz_checksum(arrays)
    for _ in range(iters):
        var start = now_ns()
        if compressed:
            savez_compressed(path, arrays)
        else:
            savez(path, arrays)
        var stop = now_ns()
        samples.add(stop - start, expected)
    samples.report()


def _npz_checksum(arrays: List[NDArray]) raises -> Float64:
    """Sum of the per-array checksums."""
    var total = 0.0
    for i in range(len(arrays)):
        total += _array_checksum(arrays[i])
    return total


def bench_load_npz(name: String, path: String, iters: Int) raises:
    """Measure one eager ``.npz`` load and key lookup per sample."""
    var samples = Samples(name)
    for _ in range(5):
        var warm = load(path)
        keep_alive(warm)
    for _ in range(iters):
        var start = now_ns()
        var result = load(path)
        var archive = result.npz()
        var total = 0.0
        for k in range(4):
            var a = archive.get(String("arr_", k))
            total += _array_checksum(a)
            keep_alive(a)
        var stop = now_ns()
        samples.add(stop - start, total)
        keep_alive(archive)
        keep_alive(result)
    samples.report()


def main() raises:
    """Run every I/O row."""
    var base = _real(N, 0.0)
    var arrays = List[NDArray]()
    for k in range(4):
        arrays.append(_real(N, Float64(k) * 100.0))

    bench_save(
        String("io.save.npy.f64.", N),
        String(BUILD, "bench_io_save.npy"),
        base,
        repeat_count(N),
    )
    bench_load(
        String("io.load.npy.f64.", N),
        String(BUILD, "bench_io_save.npy"),
        repeat_count(N),
    )

    var stored = String(BUILD, "bench_io_stored.npz")
    bench_savez(
        String("io.savez.f64.", N, "x4"),
        stored,
        arrays,
        False,
        repeat_count(4 * N),
    )
    bench_load_npz(
        String("io.load_npz.f64.", N, "x4"), stored, repeat_count(4 * N)
    )

    var compressed = String(BUILD, "bench_io_deflated.npz")
    bench_savez(
        String("io.savez_compressed.f64.", N, "x4"),
        compressed,
        arrays,
        True,
        repeat_count(4 * N),
    )
    bench_load_npz(
        String("io.load_npz_compressed.f64.", N, "x4"),
        compressed,
        repeat_count(4 * N),
    )
    keep_alive(base)
    keep_alive(arrays)
