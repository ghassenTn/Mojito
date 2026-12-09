#!/usr/bin/env python3
"""NumPy 2.5.5 / CPython 3.14 oracle benchmarks for Step 15.

Run with the authoritative venv:

    numpy_python_version/.venv/bin/python benchmarks/bench_numpy_oracle.py

Prints the same ``RESULT|name|min_ns|median_ns|checksum`` lines as the Mojo
benchmark binaries.  Each sample wraps one full public call (allocation
included) and releases the result before the clock stops, matching the Mojo
harness.  The warmup/sample counts mirror ``bench_common.repeat_count``.

Set ``OPENBLAS_NUM_THREADS=1`` (done by ``run_benchmarks.sh``) for a
single-threaded matmul comparison against the pure-Mojo v1 kernel.
"""

import statistics
import time

import numpy as np

WARMUP = 5


def now_ns():
    return time.perf_counter_ns()


def repeat_count(size):
    if size >= 1_000_000:
        return 21
    if size >= 100_000:
        return 31
    return 51


class Samples:
    def __init__(self, name, tol=None):
        self.name = name
        self.times = []
        self.checksum = 0.0
        self.tol = tol

    def add(self, elapsed, sample):
        self.times.append(elapsed)
        self.checksum += sample

    def report(self):
        suffix = f"| tol:{self.tol}" if self.tol is not None else ""
        print(
            f"RESULT| {self.name} | {min(self.times)} | "
            f"{int(statistics.median(self.times))} | {self.checksum}{suffix}"
        )


def bench(name, fn, iters, tol=None):
    samples = Samples(name, tol)
    for _ in range(WARMUP):
        fn()
    for _ in range(iters):
        t0 = now_ns()
        value = fn()
        t1 = now_ns()
        samples.add(t1 - t0, value)
    samples.report()


def main():
    print(f"# oracle: NumPy {np.__version__}")
    for n in (1000, 100_000, 1_000_000):
        iters = repeat_count(n)
        a64 = np.full((n,), 1.25, dtype=np.float64)
        b64 = np.full((n,), 0.75, dtype=np.float64)
        # np.add with two arrays (no Python-scalar weak promotion).
        bench(
            f"elementwise.add.f64.{n}",
            lambda: float(np.add(a64, b64).flat[0]),
            iters,
        )
        bench(
            f"elementwise.mul.f64.{n}",
            lambda: float(np.multiply(a64, b64).flat[0]),
            iters,
        )
        bench(
            f"elementwise.sqrt.f64.{n}",
            lambda: float(np.sqrt(a64).flat[0]),
            iters,
        )
        bench(
            f"elementwise.exp.f64.{n}",
            lambda: float(np.exp(a64).flat[0]),
            iters,
        )

        a32 = np.full((n,), 1.25, dtype=np.float32)
        b32 = np.full((n,), 0.75, dtype=np.float32)
        bench(
            f"elementwise.add.f32.{n}",
            lambda: float(np.add(a32, b32).flat[0]),
            iters,
        )
        bench(
            f"elementwise.mul.f32.{n}",
            lambda: float(np.multiply(a32, b32).flat[0]),
            iters,
        )
        bench(
            f"elementwise.sqrt.f32.{n}",
            lambda: float(np.sqrt(a32).flat[0]),
            iters,
        )
        bench(
            f"elementwise.exp.f32.{n}",
            lambda: float(np.exp(a32).flat[0]),
            iters,
        )

    scalar_a = np.full((1_000_000,), 1.25, dtype=np.float64)
    bench(
        "elementwise.scalar_add.f64.1000000",
        lambda: float((scalar_a + 2.5).flat[0]),
        repeat_count(1_000_000),
    )

    for side in (512, 1024):
        base = np.full((side, side), 1.25, dtype=np.float64)
        bench(
            f"strided.transpose_add.f64.{side}",
            lambda: float((base + base.T).flat[0]),
            21,
        )

    flat = np.full((1_000_000,), 1.25, dtype=np.float64)
    bench("reduce.sum.f64.1000000", lambda: float(flat.sum()), 21)
    bench("reduce.mean.f64.1000000", lambda: float(flat.mean()), 21)
    bench("reduce.max.f64.1000000", lambda: float(flat.max()), 21)
    matrix = np.full((1024, 1024), 1.25, dtype=np.float64)
    bench(
        "reduce.sum_axis0.f64.1024",
        lambda: float(matrix.sum(axis=0).flat[0]),
        21,
    )

    view_base = np.full((1024, 1024), 1.25, dtype=np.float64)
    VIEW_ITERS = 100_000

    def view_loop(kind):
        def run():
            sink = 0
            for _ in range(VIEW_ITERS):
                if kind == 0:
                    v = view_base.T
                elif kind == 1:
                    v = view_base[1::2, ::-1]
                else:
                    v = view_base.reshape(1024 * 1024)
                sink += v.size
            return float(sink % 1000)

        return run

    for kind, label in (
        (0, "transpose"),
        (1, "slice"),
        (2, "reshape"),
    ):
        samples = Samples(f"view.{label}.f64.100000")
        run = view_loop(kind)
        for _ in range(3):
            run()
        for _ in range(7):
            t0 = now_ns()
            sink = run()
            t1 = now_ns()
            samples.add((t1 - t0) // VIEW_ITERS, sink)
        samples.report()

    for side in (128, 256):
        a64 = np.full((side, side), 1.25, dtype=np.float64)
        b64 = np.full((side, side), 0.75, dtype=np.float64)
        a32 = a64.astype(np.float32)
        b32 = b64.astype(np.float32)
        bench(
            f"linalg.matmul.f64.{side}",
            lambda: float((a64 @ b64).flat[0]),
            31,
        )
        bench(
            f"linalg.matmul.f32.{side}",
            lambda: float((a32 @ b32).flat[0]),
            31,
        )

    # FFT-1 1-D rows.  The checksum is the sum of magnitudes over the whole
    # result; ``tol`` is a relative comparison because a different butterfly
    # order changes the low bits of every value.
    FFT_TOL = 1e-9

    def real_input(n):
        index = np.arange(n, dtype=np.int64)
        return ((index * 37) % 101) * 0.25 - 3.0

    def spectrum_input(m):
        index = np.arange(m, dtype=np.int64)
        return (((index * 13) % 71) * 0.5 - 2.0) + 1j * (
            ((index * 7) % 53) * 0.25 - 1.0
        )

    def real_grid(shape):
        size = int(np.prod(shape))
        return real_input(size).reshape(shape)

    def spectrum_grid(shape):
        size = int(np.prod(shape))
        return spectrum_input(size).reshape(shape)

    def sum_complex_magnitude(result):
        return float(np.sum(np.abs(result.real)) + np.sum(np.abs(result.imag)))

    for n in (64, 256, 1024, 4096, 16384, 65536, 262144, 1048576):
        data = real_input(n)
        bench(
            f"fft.fft.f64.{n}",
            lambda data=data: sum_complex_magnitude(np.fft.fft(data)),
            repeat_count(n),
            FFT_TOL,
        )
    for n in (67, 251, 1009, 4001, 16379, 65521, 262147):
        data = real_input(n)
        bench(
            f"fft.fft.f64.{n}",
            lambda data=data: sum_complex_magnitude(np.fft.fft(data)),
            repeat_count(n),
            FFT_TOL,
        )
    for n in (1000, 4000, 16000, 64000, 250000):
        data = real_input(n)
        bench(
            f"fft.fft.f64.{n}",
            lambda data=data: sum_complex_magnitude(np.fft.fft(data)),
            repeat_count(n),
            FFT_TOL,
        )

    for n in (1024, 65536, 1048576):
        data = real_input(n)
        bench(
            f"fft.rfft.f64.{n}",
            lambda data=data: sum_complex_magnitude(np.fft.rfft(data)),
            repeat_count(n),
            FFT_TOL,
        )
        spectrum = spectrum_input(n // 2 + 1)
        bench(
            f"fft.irfft.f64.{n}",
            lambda spectrum=spectrum, n=n: float(
                np.sum(np.abs(np.fft.irfft(spectrum, n=n)))
            ),
            repeat_count(n),
            FFT_TOL,
        )

    shifted = real_input(1048576)
    bench(
        "fft.fftshift.f64.1048576",
        lambda: float(np.sum(np.abs(np.fft.fftshift(shifted)))),
        repeat_count(1048576),
        FFT_TOL,
    )

    # 2-D and 3-D rows (FFT-2), mirroring ``bench_fft.mojo``.
    grid2 = real_grid((256, 256))
    spec2 = spectrum_grid((256, 256))
    half2 = spectrum_grid((256, 129))
    bench(
        "fft.fft2.f64.256x256",
        lambda: sum_complex_magnitude(np.fft.fft2(grid2)),
        repeat_count(65536),
        FFT_TOL,
    )
    bench(
        "fft.ifft2.c128.256x256",
        lambda: sum_complex_magnitude(np.fft.ifft2(spec2)),
        repeat_count(65536),
        FFT_TOL,
    )
    bench(
        "fft.rfft2.f64.256x256",
        lambda: sum_complex_magnitude(np.fft.rfft2(grid2)),
        repeat_count(65536),
        FFT_TOL,
    )
    bench(
        "fft.irfft2.c128.256x256",
        lambda: float(
            np.sum(np.abs(np.fft.irfft2(half2, s=(256, 256))))
        ),
        repeat_count(65536),
        FFT_TOL,
    )

    for side in (512, 1024):
        shape = (side, side)
        half_shape = (side, side // 2 + 1)
        grid = real_grid(shape)
        half = spectrum_grid(half_shape)
        points = side * side
        bench(
            f"fft.fft2.f64.{side}x{side}",
            lambda grid=grid: sum_complex_magnitude(np.fft.fft2(grid)),
            repeat_count(points),
            FFT_TOL,
        )
        bench(
            f"fft.rfft2.f64.{side}x{side}",
            lambda grid=grid: sum_complex_magnitude(np.fft.rfft2(grid)),
            repeat_count(points),
            FFT_TOL,
        )
        bench(
            f"fft.irfft2.c128.{side}x{side}",
            lambda half=half, shape=shape: float(
                np.sum(np.abs(np.fft.irfft2(half, s=shape)))
            ),
            repeat_count(points),
            FFT_TOL,
        )

    grid3 = real_grid((32, 32, 32))
    spec3 = spectrum_grid((32, 32, 32))
    half3 = spectrum_grid((32, 32, 17))
    bench(
        "fft.fftn.f64.32x32x32",
        lambda: sum_complex_magnitude(np.fft.fftn(grid3)),
        repeat_count(32768),
        FFT_TOL,
    )
    bench(
        "fft.ifftn.c128.32x32x32",
        lambda: sum_complex_magnitude(np.fft.ifftn(spec3)),
        repeat_count(32768),
        FFT_TOL,
    )
    bench(
        "fft.rfftn.f64.32x32x32",
        lambda: sum_complex_magnitude(np.fft.rfftn(grid3)),
        repeat_count(32768),
        FFT_TOL,
    )
    bench(
        "fft.irfftn.c128.32x32x32",
        lambda: float(
            np.sum(np.abs(np.fft.irfftn(half3, s=(32, 32, 32))))
        ),
        repeat_count(32768),
        FFT_TOL,
    )

    for side in (64, 128):
        shape = (side, side, side)
        half_shape = (side, side, side // 2 + 1)
        grid = real_grid(shape)
        half = spectrum_grid(half_shape)
        points = side * side * side
        bench(
            f"fft.fftn.f64.{side}x{side}x{side}",
            lambda grid=grid: sum_complex_magnitude(np.fft.fftn(grid)),
            repeat_count(points),
            FFT_TOL,
        )
        bench(
            f"fft.rfftn.f64.{side}x{side}x{side}",
            lambda grid=grid: sum_complex_magnitude(np.fft.rfftn(grid)),
            repeat_count(points),
            FFT_TOL,
        )
        bench(
            f"fft.irfftn.c128.{side}x{side}x{side}",
            lambda half=half, shape=shape: float(
                np.sum(np.abs(np.fft.irfftn(half, s=shape)))
            ),
            repeat_count(points),
            FFT_TOL,
        )

    for n in (4096, 1048576):
        bench(
            f"window.hanning.f64.{n}",
            lambda n=n: float(np.sum(np.hanning(n))),
            repeat_count(n),
            FFT_TOL,
        )
        bench(
            f"window.kaiser.f64.{n}",
            lambda n=n: float(np.sum(np.kaiser(n, 6.0))),
            repeat_count(n),
            FFT_TOL,
        )


if __name__ == "__main__":
    main()
