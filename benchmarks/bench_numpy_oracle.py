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
    for n in (120, 300, 600, 1000, 4000, 16000, 64000, 250000):
        data = real_input(n)
        bench(
            f"fft.fft.f64.{n}",
            lambda data=data: sum_complex_magnitude(np.fft.fft(data)),
            repeat_count(n),
            FFT_TOL,
        )

    for n in (1024, 65536, 1048576, 1000, 1009, 64000, 250000):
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

    # ---- Step 18 / v1.2.0: mojito.random benchmarks ----
    RAND_TOL = 1e-11

    def bench_rand(name, work_fn, checksum_fn, iters):
        samples = Samples(name, RAND_TOL)
        for _ in range(WARMUP):
            work_fn()
        for _ in range(iters):
            t0 = now_ns()
            res = work_fn()
            t1 = now_ns()
            samples.add(t1 - t0, checksum_fn(res))
        samples.report()

    def sum_abs_f64(a):
        return float(np.sum(np.abs(a), dtype=np.float64))

    def sum_int(a):
        return float(int(np.sum(a, dtype=np.int64)))

    full_sizes = (64, 256, 1024, 4096, 16384, 65536, 262144, 1048576)
    quad_sizes = (64, 1024, 65536, 1048576)
    big_sizes = (65536, 1048576)

    for n in full_sizes:
        iters = repeat_count(n)
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.random.pcg64.f64.{n}",
            lambda r=r, n=n: r.random(n, dtype=np.float64),
            sum_abs_f64,
            iters,
        )
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.random.pcg64.f32.{n}",
            lambda r=r, n=n: r.random(n, dtype=np.float32),
            sum_abs_f64,
            iters,
        )
        r = np.random.Generator(np.random.Philox(42))
        bench_rand(
            f"random.random.philox.f64.{n}",
            lambda r=r, n=n: r.random(n, dtype=np.float64),
            sum_abs_f64,
            iters,
        )
        r = np.random.Generator(np.random.Philox(42))
        bench_rand(
            f"random.random.philox.f32.{n}",
            lambda r=r, n=n: r.random(n, dtype=np.float32),
            sum_abs_f64,
            iters,
        )

    for n in quad_sizes:
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.uniform.pcg64.f64.{n}",
            lambda r=r, n=n: r.uniform(-2.5, 7.5, n),
            sum_abs_f64,
            repeat_count(n),
        )

    for n in full_sizes:
        iters = repeat_count(n)
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.standard_normal.pcg64.f64.{n}",
            lambda r=r, n=n: r.standard_normal(n, dtype=np.float64),
            sum_abs_f64,
            iters,
        )
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.standard_normal.pcg64.f32.{n}",
            lambda r=r, n=n: r.standard_normal(n, dtype=np.float32),
            sum_abs_f64,
            iters,
        )
        r = np.random.Generator(np.random.Philox(42))
        bench_rand(
            f"random.standard_normal.philox.f64.{n}",
            lambda r=r, n=n: r.standard_normal(n, dtype=np.float64),
            sum_abs_f64,
            iters,
        )

    for n in quad_sizes:
        iters = repeat_count(n)
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.integers.pcg64.i64.{n}",
            lambda r=r, n=n: r.integers(0, 1000, n, dtype=np.int64),
            sum_int,
            iters,
        )
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.integers.pcg64.i32.{n}",
            lambda r=r, n=n: r.integers(0, 1000, n, dtype=np.int32),
            sum_int,
            iters,
        )
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.integers.pcg64.i64_pow2.{n}",
            lambda r=r, n=n: r.integers(0, 1024, n, dtype=np.int64),
            sum_int,
            iters,
        )

    for n in quad_sizes:
        iters = repeat_count(n)
        weights = ((np.arange(n, dtype=np.int64) & 255) + 1).astype(np.float64)

        def make_shuf(dt):
            r_s = np.random.Generator(np.random.PCG64(42))
            arr = np.arange(n, dtype=dt)

            def work():
                r_s.shuffle(arr)
                return arr

            return work

        bench_rand(
            f"random.shuffle.pcg64.i64.{n}",
            make_shuf(np.int64),
            lambda a, w=weights: float(np.sum(a.astype(np.float64) * w)),
            iters,
        )
        bench_rand(
            f"random.shuffle.pcg64.f64.{n}",
            make_shuf(np.float64),
            lambda a, w=weights: float(np.sum(a * w)),
            iters,
        )

    for n in big_sizes:
        iters = repeat_count(n)
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.gamma.pcg64.2_5.{n}",
            lambda r=r, n=n: r.gamma(2.5, 1.0, n),
            sum_abs_f64,
            iters,
        )
        r = np.random.Generator(np.random.PCG64(42))
        bench_rand(
            f"random.poisson.pcg64.25.{n}",
            lambda r=r, n=n: r.poisson(25.0, n),
            sum_int,
            iters,
        )

    # ------------------------------------------------------------------
    # Step 19 (Mojito v1.3.0) — mojito.linalg benchmarks
    # ------------------------------------------------------------------
    def bench_la(name, fn, ck_fn, warm, iters, tol):
        samples = Samples(name, tol)
        for _ in range(warm):
            fn()
        for _ in range(iters):
            t0 = now_ns()
            res = fn()
            t1 = now_ns()
            samples.add(t1 - t0, ck_fn(res))
        samples.report()

    for n in (16, 64, 128, 256, 512, 1024):
        warm = 1 if n >= 512 else (2 if n >= 256 else (3 if n >= 128 else 5))
        iters = 3 if n >= 1024 else (5 if n >= 512 else (11 if n >= 256 else (21 if n >= 128 else 51)))
        iters_heavy = 2 if n >= 1024 else (3 if n >= 512 else iters)

        rng = np.random.default_rng(42)
        g = rng.standard_normal((n, n))
        b_mat = rng.standard_normal((n, n))
        b_vec = rng.standard_normal((n,))
        a_ls = rng.standard_normal((2 * n, n))
        b_ls = rng.standard_normal((2 * n,))

        eye_n = np.eye(n, dtype=np.float64)
        sqn = np.sqrt(float(n))
        a_gen = g + eye_n * sqn
        a_det = g * (1.0 / sqn) + eye_n * 1.5
        s_spd = (g.T @ g) * (1.0 / float(n)) + eye_n
        a32 = a_gen.astype(np.float32)
        b32 = b_mat.astype(np.float32)
        bv32 = b_vec.astype(np.float32)

        bench_la(f"linalg.matmul.f64.{n}", lambda: np.matmul(a_gen, b_mat), lambda r: float(np.sum(r)), warm, iters, 1e-6)
        bench_la(f"linalg.matmul.f32.{n}", lambda: np.matmul(a32, b32), lambda r: float(np.sum(r, dtype=np.float64)), warm, iters, 1e-4)
        bench_la(f"linalg.solve.f64.{n}", lambda: np.linalg.solve(a_gen, b_vec), lambda r: float(np.sum(np.abs(r))), warm, iters, 1e-6)
        if n in (128, 256):
            bench_la(f"linalg.solve.f32.{n}", lambda: np.linalg.solve(a32, bv32), lambda r: float(np.sum(np.abs(r), dtype=np.float64)), warm, iters, 1e-4)
        bench_la(f"linalg.inv.f64.{n}", lambda: np.linalg.inv(a_gen), lambda r: float(np.sum(np.abs(r))), warm, iters, 1e-6)
        bench_la(f"linalg.det.f64.{n}", lambda: np.linalg.det(a_det), lambda r: float(np.log(abs(float(r)))), warm, iters, 1e-6)
        bench_la(f"linalg.cholesky.f64.{n}", lambda: np.linalg.cholesky(s_spd), lambda r: float(np.sum(r)), warm, iters, 1e-6)
        bench_la(f"linalg.qr.f64.{n}", lambda: np.linalg.qr(a_gen), lambda r: float(np.sum(np.abs(np.diag(r[1])))), warm, iters, 1e-6)
        bench_la(f"linalg.svd.f64.{n}", lambda: np.linalg.svd(a_gen, full_matrices=False), lambda r: float(np.sum(r[1])), warm, iters_heavy, 1e-6)
        bench_la(f"linalg.eigh.f64.{n}", lambda: np.linalg.eigh(s_spd), lambda r: float(np.sum(np.abs(r[0]))), warm, iters_heavy, 1e-6)
        bench_la(f"linalg.eig.f64.{n}", lambda: np.linalg.eig(a_gen), lambda r: float(np.sum(np.abs(r[0]))), warm, iters_heavy, 1e-5)
        bench_la(f"linalg.lstsq.f64.{n}", lambda: np.linalg.lstsq(a_ls, b_ls, rcond=None), lambda r: float(np.sum(np.abs(r[0]))), warm, iters_heavy, 1e-6)
        bench_la(f"linalg.norm.f64.{n}", lambda: np.linalg.norm(a_gen), lambda r: float(r), warm, iters, 1e-6)
        bench_la(f"linalg.norm.f32.{n}", lambda: np.linalg.norm(a32), lambda r: float(r), warm, iters, 1e-4)

    # ------------------------------------------------------------------
    # Step 21 (Mojito v1.4.0) — NumPy-compatible binary I/O
    # ------------------------------------------------------------------
    io_n = 1048576
    io_base = real_input(io_n)
    io_arrays = [real_input(io_n) + 100.0 * k for k in range(4)]

    def io_sum(a):
        return float(a[0] + a[io_n // 2] + a[io_n - 1])

    def io_npz_sum(path):
        with np.load(path) as archive:
            return float(sum(io_sum(archive[key]) for key in archive.files))

    io_npy = "build/numpy_io.npy"
    io_stored = "build/numpy_io_stored.npz"
    io_deflated = "build/numpy_io_deflated.npz"
    np.save(io_npy, io_base)
    np.savez(io_stored, *io_arrays)
    np.savez_compressed(io_deflated, *io_arrays)

    io_iters = repeat_count(io_n)
    bench(
        f"io.save.npy.f64.{io_n}",
        lambda: (np.save(io_npy, io_base), io_sum(io_base))[1],
        io_iters,
    )
    bench(
        f"io.load.npy.f64.{io_n}",
        lambda: io_sum(np.load(io_npy)),
        io_iters,
    )
    bench(
        f"io.savez.f64.{io_n}x4",
        lambda: (np.savez(io_stored, *io_arrays),
                 sum(io_sum(a) for a in io_arrays))[1],
        repeat_count(4 * io_n),
    )
    bench(
        f"io.load_npz.f64.{io_n}x4",
        lambda: io_npz_sum(io_stored),
        repeat_count(4 * io_n),
    )
    bench(
        f"io.savez_compressed.f64.{io_n}x4",
        lambda: (np.savez_compressed(io_deflated, *io_arrays),
                 sum(io_sum(a) for a in io_arrays))[1],
        repeat_count(4 * io_n),
    )
    bench(
        f"io.load_npz_compressed.f64.{io_n}x4",
        lambda: io_npz_sum(io_deflated),
        repeat_count(4 * io_n),
    )

    # ------------------------------------------------------------------
    # Step 20 (Mojito v1.3.1) — O(n log n) sorting & O(n) introselect
    # ------------------------------------------------------------------
    ns = 100000
    rng_s = np.random.default_rng(42)
    s_f64 = rng_s.random(ns, dtype=np.float64)
    s_i64 = rng_s.integers(0, 1000000000, size=ns, dtype=np.int64)
    s_sorted = np.arange(ns, dtype=np.float64) * 0.25
    s_dup = ((np.arange(ns, dtype=np.int64) * 37) % 16).astype(np.float64)

    def ck_sorted(r):
        return float(r[0] + r[ns // 4] + r[ns // 2] + r[3 * ns // 4] + r[ns - 1])

    def ck_argsort(a):
        return lambda idx: float(a[idx[0]] + a[idx[ns // 2]] + a[idx[ns - 1]])

    bench_la("sort.quick.f64.100000", lambda: np.sort(s_f64, kind="quicksort"), ck_sorted, 3, 11, 1e-12)
    bench_la("sort.stable.f64.100000", lambda: np.sort(s_f64, kind="stable"), ck_sorted, 3, 11, 1e-12)
    bench_la("sort.heap.f64.100000", lambda: np.sort(s_f64, kind="heapsort"), ck_sorted, 3, 11, 1e-12)
    bench_la("sort.quick.i64.100000", lambda: np.sort(s_i64, kind="quicksort"), ck_sorted, 3, 11, 1e-12)
    bench_la("sort.stable.f64_sorted.100000", lambda: np.sort(s_sorted, kind="stable"), ck_sorted, 3, 11, 1e-12)
    bench_la("sort.quick.f64_dup.100000", lambda: np.sort(s_dup, kind="quicksort"), ck_sorted, 3, 11, 1e-12)
    bench_la("argsort.quick.f64.100000", lambda: np.argsort(s_f64, kind="quicksort"), ck_argsort(s_f64), 3, 11, 1e-12)
    bench_la("argsort.stable.f64.100000", lambda: np.argsort(s_f64, kind="stable"), ck_argsort(s_f64), 3, 11, 1e-12)
    bench_la("partition.f64.100000", lambda: np.partition(s_f64, ns // 2), lambda r: float(r[ns // 2]), 3, 11, 1e-12)
    bench_la("argpartition.f64.100000", lambda: np.argpartition(s_f64, ns // 2), lambda idx: float(s_f64[idx[ns // 2]]), 3, 11, 1e-12)


if __name__ == "__main__":
    main()
