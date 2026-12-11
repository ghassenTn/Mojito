"""FFT benchmark rows (1-D in FFT-1, 2-D/3-D in FFT-2), matching
``bench_numpy_oracle.py``.

Every measured region is one public call (allocation included).  The checksum
is the sum of ``|re| + |im|`` (or ``|x|`` for real outputs) over the whole
result, so it depends on every output element without introducing cancellation.

FFT checksums are compared with a relative tolerance (``|tol:<rel>``) because a
different butterfly order changes the low bits of every value; the v1.0
elementwise/reduce/view/linalg rows keep the exact string comparison.

Build with::

    mojo build -O3 -I src -I benchmarks benchmarks/bench_fft.mojo \
        -o build/bench_fft
"""

from std.collections import List

from bench_common import Samples, now_ns, repeat_count, WARMUP_ITERS
from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.scalar import ComplexSIMD
from mojito import fft, hanning, kaiser


comptime TOL = 1e-9
"""Relative tolerance for FFT checksums (sum-of-magnitudes conditioning)."""


def _real_input(n: Int) raises -> NDArray:
    """Exact binary input: quarter-integers in ``[-3, 22]``."""
    var a = empty(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.FLOAT64))
    for i in range(n):
        a.set_item(Float64((i * 37) % 101) * 0.25 - 3.0, i)
    return a


def _spectrum_input(m: Int) raises -> NDArray:
    """Exact binary complex input with a deterministic re/im pattern."""
    var a = empty(List[Int](length=1, fill=m), DTypeDesc(DTypeCode.COMPLEX128))
    for i in range(m):
        a.set_item(
            ComplexSIMD[DType.float64, 1](
                Float64((i * 13) % 71) * 0.5 - 2.0,
                Float64((i * 7) % 53) * 0.25 - 1.0,
            ),
            i,
        )
    return a


def _real_grid(imm shape: List[Int]) raises -> NDArray:
    """C-order real grid matching the oracle's ``real_grid``."""
    var size = 1
    for extent in shape:
        size *= extent
    return _real_input(size).reshape(shape.copy())


def _spectrum_grid(imm shape: List[Int]) raises -> NDArray:
    """C-order complex grid matching the oracle's ``spectrum_grid``."""
    var size = 1
    for extent in shape:
        size *= extent
    return _spectrum_input(size).reshape(shape.copy())


def _sum_complex_magnitude(imm a: NDArray) raises -> Float64:
    var total = 0.0
    for i in range(a.size()):
        var value = a.item(i).as_complex128()
        total += abs(value.re) + abs(value.im)
    return total


def _sum_real_magnitude(imm a: NDArray) raises -> Float64:
    var total = 0.0
    for i in range(a.size()):
        total += abs(a.item(i).as_float64())
    return total


def bench_fft(name: String, a: NDArray, iters: Int) raises:
    var samples = Samples(name, TOL)
    for _ in range(WARMUP_ITERS):
        var sink = fft.fft(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var result = fft.fft(a)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_complex_magnitude(result))
    samples.report()


def bench_rfft(name: String, a: NDArray, iters: Int) raises:
    var samples = Samples(name, TOL)
    for _ in range(WARMUP_ITERS):
        var sink = fft.rfft(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var result = fft.rfft(a)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_complex_magnitude(result))
    samples.report()


def bench_irfft(name: String, a: NDArray, n: Int, iters: Int) raises:
    var samples = Samples(name, TOL)
    for _ in range(WARMUP_ITERS):
        var sink = fft.irfft(a, n=n)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var result = fft.irfft(a, n=n)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_real_magnitude(result))
    samples.report()


def _nd_call(a: NDArray, imm s: List[Int], kind: Int) raises -> NDArray:
    """Dispatch one N-D benchmark row."""
    if kind == 0:
        return fft.fft2(a)
    if kind == 1:
        return fft.ifft2(a)
    if kind == 2:
        return fft.rfft2(a)
    if kind == 3:
        return fft.irfft2(a, s=s.copy())
    if kind == 4:
        return fft.fftn(a)
    if kind == 5:
        return fft.ifftn(a)
    if kind == 6:
        return fft.rfftn(a)
    return fft.irfftn(a, s=s.copy())


def bench_nd(
    name: String, a: NDArray, imm s: List[Int], kind: Int, iters: Int
) raises:
    var samples = Samples(name, TOL)
    var output_is_real = kind == 3 or kind == 7
    for _ in range(WARMUP_ITERS):
        var sink = _nd_call(a, s, kind)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var result = _nd_call(a, s, kind)
        var t1 = now_ns()
        var checksum = _sum_real_magnitude(
            result
        ) if output_is_real else _sum_complex_magnitude(result)
        samples.add(t1 - t0, checksum)
    samples.report()


def bench_fftshift(name: String, a: NDArray, iters: Int) raises:
    var samples = Samples(name, TOL)
    for _ in range(WARMUP_ITERS):
        var sink = fft.fftshift(a)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var result = fft.fftshift(a)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_real_magnitude(result))
    samples.report()


def bench_hanning(name: String, n: Int, iters: Int) raises:
    var samples = Samples(name, TOL)
    for _ in range(WARMUP_ITERS):
        var sink = hanning(n)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var result = hanning(n)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_real_magnitude(result))
    samples.report()


def bench_kaiser(name: String, n: Int, beta: Float64, iters: Int) raises:
    var samples = Samples(name, TOL)
    for _ in range(WARMUP_ITERS):
        var sink = kaiser(n, beta)
        _ = sink
    for _ in range(iters):
        var t0 = now_ns()
        var result = kaiser(n, beta)
        var t1 = now_ns()
        samples.add(t1 - t0, _sum_real_magnitude(result))
    samples.report()


def main() raises:
    var powers = List[Int]()
    for size in [64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]:
        powers.append(size)
    var primes = List[Int]()
    for size in [67, 251, 1009, 4001, 16379, 65521, 262147]:
        primes.append(size)
    var smooth = List[Int]()
    for size in [120, 300, 600, 1000, 4000, 16000, 64000, 250000]:
        smooth.append(size)

    for n in powers:
        bench_fft(String("fft.fft.f64.", n), _real_input(n), repeat_count(n))
    for n in primes:
        bench_fft(String("fft.fft.f64.", n), _real_input(n), repeat_count(n))
    for n in smooth:
        bench_fft(String("fft.fft.f64.", n), _real_input(n), repeat_count(n))

    for n in [1024, 65536, 1048576, 1000, 1009, 64000, 250000]:
        bench_rfft(String("fft.rfft.f64.", n), _real_input(n), repeat_count(n))
        bench_irfft(
            String("fft.irfft.f64.", n),
            _spectrum_input(n // 2 + 1),
            n,
            repeat_count(n),
        )

    bench_fftshift(
        "fft.fftshift.f64.1048576", _real_input(1048576), repeat_count(1048576)
    )

    # 2-D and 3-D rows (FFT-2).  Square powers of two keep the line kernels
    # on the pure radix-2 path; the checksum is the same sum-of-magnitudes.
    var no_shape: List[Int] = []

    var shape2: List[Int] = [256, 256]
    var half2_shape: List[Int] = [256, 129]
    var grid2 = _real_grid(shape2.copy())
    var spec2 = _spectrum_grid(shape2.copy())
    var half2 = _spectrum_grid(half2_shape)
    bench_nd("fft.fft2.f64.256x256", grid2, no_shape, 0, repeat_count(65536))
    bench_nd("fft.ifft2.c128.256x256", spec2, no_shape, 1, repeat_count(65536))
    bench_nd("fft.rfft2.f64.256x256", grid2, no_shape, 2, repeat_count(65536))
    bench_nd(
        "fft.irfft2.c128.256x256",
        half2,
        shape2.copy(),
        3,
        repeat_count(65536),
    )

    for side in [512, 1024]:
        var shape: List[Int] = [side, side]
        var half_shape: List[Int] = [side, side // 2 + 1]
        var grid = _real_grid(shape.copy())
        var half = _spectrum_grid(half_shape)
        var points = side * side
        bench_nd(
            String("fft.fft2.f64.", side, "x", side),
            grid,
            no_shape,
            0,
            repeat_count(points),
        )
        bench_nd(
            String("fft.rfft2.f64.", side, "x", side),
            grid,
            no_shape,
            2,
            repeat_count(points),
        )
        bench_nd(
            String("fft.irfft2.c128.", side, "x", side),
            half,
            shape.copy(),
            3,
            repeat_count(points),
        )

    var shape3: List[Int] = [32, 32, 32]
    var half3_shape: List[Int] = [32, 32, 17]
    var grid3 = _real_grid(shape3.copy())
    var spec3 = _spectrum_grid(shape3.copy())
    var half3 = _spectrum_grid(half3_shape)
    bench_nd("fft.fftn.f64.32x32x32", grid3, no_shape, 4, repeat_count(32768))
    bench_nd("fft.ifftn.c128.32x32x32", spec3, no_shape, 5, repeat_count(32768))
    bench_nd("fft.rfftn.f64.32x32x32", grid3, no_shape, 6, repeat_count(32768))
    bench_nd(
        "fft.irfftn.c128.32x32x32",
        half3,
        shape3.copy(),
        7,
        repeat_count(32768),
    )

    for side in [64, 128]:
        var shape: List[Int] = [side, side, side]
        var half_shape: List[Int] = [side, side, side // 2 + 1]
        var grid = _real_grid(shape.copy())
        var half = _spectrum_grid(half_shape)
        var points = side * side * side
        bench_nd(
            String("fft.fftn.f64.", side, "x", side, "x", side),
            grid,
            no_shape,
            4,
            repeat_count(points),
        )
        bench_nd(
            String("fft.rfftn.f64.", side, "x", side, "x", side),
            grid,
            no_shape,
            6,
            repeat_count(points),
        )
        bench_nd(
            String("fft.irfftn.c128.", side, "x", side, "x", side),
            half,
            shape.copy(),
            7,
            repeat_count(points),
        )

    for n in [4096, 1048576]:
        bench_hanning(String("window.hanning.f64.", n), n, repeat_count(n))
        bench_kaiser(String("window.kaiser.f64.", n), n, 6.0, repeat_count(n))
