"""Linear algebra benchmark suite (Mojito v1.3.0), matching ``bench_numpy_oracle.py``.

Measures single-threaded AVX2/FMA performance across ``N in {16, 64, 128, 256, 512, 1024}``
for ``matmul`` (f64/f32), ``solve`` (f64 + f32), ``inv``, ``det``, ``cholesky``,
``qr``, ``svd``, ``eigh``, ``eig``, ``lstsq``, and ``norm`` (f64/f32).

Build with::

    mojo build -O3 -I src -I benchmarks benchmarks/bench_linalg.mojo \
        -o build/bench_linalg
"""

from std.collections import List
from std.math import abs, log, sqrt

from bench_common import Samples, now_ns
import mojito as mj
from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.linalg import (
    cholesky,
    det,
    eig,
    eigh,
    inv,
    lstsq,
    matmul,
    norm,
    qr,
    solve,
    svd,
)
from mojito.random import default_rng


comptime F32 = DTypeDesc(DTypeCode.FLOAT32)
comptime TOL_F64: Float64 = 1e-6
comptime TOL_EIG: Float64 = 1e-5
comptime TOL_F32: Float64 = 1e-4


def _sh1(n: Int) -> List[Int]:
    return [n]


def _sh2(m: Int, n: Int) -> List[Int]:
    return [m, n]


def _la_warmup(n: Int) -> Int:
    if n >= 512:
        return 1
    if n >= 256:
        return 2
    if n >= 128:
        return 3
    return 5


def _la_iters(n: Int, heavy: Bool = False) -> Int:
    if n >= 1024:
        return 2 if heavy else 3
    if n >= 512:
        return 3 if heavy else 5
    if n >= 256:
        return 11
    if n >= 128:
        return 21
    return 51


def _sum_f64(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_offset(a.offset()).unsafe_bitcast[Float64]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        acc += p.unsafe_load(i)
    _ = a.size()
    return acc


def _sum_f32(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_offset(a.offset()).unsafe_bitcast[Float32]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        acc += Float64(p.unsafe_load(i))
    _ = a.size()
    return acc


def _sum_abs_f64(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_offset(a.offset()).unsafe_bitcast[Float64]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        acc += abs(p.unsafe_load(i))
    _ = a.size()
    return acc


def _sum_abs_f32(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_offset(a.offset()).unsafe_bitcast[Float32]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        acc += abs(Float64(p.unsafe_load(i)))
    _ = a.size()
    return acc


def _sum_abs_c128(imm a: NDArray) -> Float64:
    var p = a.data_ptr().unsafe_offset(a.offset()).unsafe_bitcast[Float64]()
    var n = a.size()
    var acc = 0.0
    for i in range(n):
        var re = p.unsafe_load(2 * i)
        var im = p.unsafe_load(2 * i + 1)
        acc += sqrt(re * re + im * im)
    _ = a.size()
    return acc


def _sum_abs_diag_f64(imm r: NDArray) -> Float64:
    var n = r.shape(0)
    var p = r.data_ptr().unsafe_offset(r.offset()).unsafe_bitcast[Float64]()
    var acc = 0.0
    for i in range(n):
        acc += abs(p.unsafe_load(i * n + i))
    _ = r.size()
    return acc


def main() raises:
    var sizes: List[Int] = [16, 64, 128, 256, 512, 1024]
    for si in range(len(sizes)):
        var n = sizes[si]
        var warm = _la_warmup(n)
        var iters = _la_iters(n, False)
        var iters_heavy = _la_iters(n, True)

        # Bit-identical inputs via default_rng(42) matching bench_numpy_oracle.py
        var rng = default_rng(42)
        var g = rng.standard_normal(_sh2(n, n))
        var b_mat = rng.standard_normal(_sh2(n, n))
        var b_vec = rng.standard_normal(_sh1(n))
        var a_ls = rng.standard_normal(_sh2(2 * n, n))
        var b_ls = rng.standard_normal(_sh1(2 * n))

        var eye_n = mj.eye(n)
        var sqn = sqrt(Float64(n))
        var a_gen = g + eye_n * sqn
        var a_det = g * (1.0 / sqn) + eye_n * 1.5
        var s_spd = matmul(g.transpose([1, 0]), g) * (1.0 / Float64(n)) + eye_n
        var a32 = a_gen.astype(F32)
        var b32 = b_mat.astype(F32)
        var bv32 = b_vec.astype(F32)

        # 1. matmul f64
        var s_mm64 = Samples(String("linalg.matmul.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = matmul(a_gen, b_mat)
        for _ in range(iters):
            var t0 = now_ns()
            var out = matmul(a_gen, b_mat)
            var t1 = now_ns()
            s_mm64.add(t1 - t0, _sum_f64(out))
        s_mm64.report()

        # 2. matmul f32
        var s_mm32 = Samples(String("linalg.matmul.f32.", n), TOL_F32)
        for _ in range(warm):
            _ = matmul(a32, b32)
        for _ in range(iters):
            var t0 = now_ns()
            var out = matmul(a32, b32)
            var t1 = now_ns()
            s_mm32.add(t1 - t0, _sum_f32(out))
        s_mm32.report()

        # 3. solve f64 (+ f32 at 128, 256)
        var s_sol64 = Samples(String("linalg.solve.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = solve(a_gen, b_vec)
        for _ in range(iters):
            var t0 = now_ns()
            var out = solve(a_gen, b_vec)
            var t1 = now_ns()
            s_sol64.add(t1 - t0, _sum_abs_f64(out))
        s_sol64.report()

        if n == 128 or n == 256:
            var s_sol32 = Samples(String("linalg.solve.f32.", n), TOL_F32)
            for _ in range(warm):
                _ = solve(a32, bv32)
            for _ in range(iters):
                var t0 = now_ns()
                var out = solve(a32, bv32)
                var t1 = now_ns()
                s_sol32.add(t1 - t0, _sum_abs_f32(out))
            s_sol32.report()

        # 4. inv f64
        var s_inv = Samples(String("linalg.inv.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = inv(a_gen)
        for _ in range(iters):
            var t0 = now_ns()
            var out = inv(a_gen)
            var t1 = now_ns()
            s_inv.add(t1 - t0, _sum_abs_f64(out))
        s_inv.report()

        # 5. det f64
        var s_det = Samples(String("linalg.det.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = det(a_det)
        for _ in range(iters):
            var t0 = now_ns()
            var out = det(a_det)
            var t1 = now_ns()
            s_det.add(t1 - t0, log(abs(out.item_as[DType.float64]())))
        s_det.report()

        # 6. cholesky f64
        var s_chol = Samples(String("linalg.cholesky.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = cholesky(s_spd)
        for _ in range(iters):
            var t0 = now_ns()
            var out = cholesky(s_spd)
            var t1 = now_ns()
            s_chol.add(t1 - t0, _sum_f64(out))
        s_chol.report()

        # 7. qr f64
        var s_qr = Samples(String("linalg.qr.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = qr(a_gen)
        for _ in range(iters):
            var t0 = now_ns()
            var out = qr(a_gen)
            var t1 = now_ns()
            s_qr.add(t1 - t0, _sum_abs_diag_f64(out.R))
        s_qr.report()

        # 8. svd (full_matrices=False) f64
        var s_svd = Samples(String("linalg.svd.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = svd(a_gen, full_matrices=False)
        for _ in range(iters_heavy):
            var t0 = now_ns()
            var out = svd(a_gen, full_matrices=False)
            var t1 = now_ns()
            s_svd.add(t1 - t0, _sum_f64(out.S))
        s_svd.report()

        # 9. eigh f64
        var s_eigh = Samples(String("linalg.eigh.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = eigh(s_spd)
        for _ in range(iters_heavy):
            var t0 = now_ns()
            var out = eigh(s_spd)
            var t1 = now_ns()
            s_eigh.add(t1 - t0, _sum_abs_f64(out.eigenvalues))
        s_eigh.report()

        # 10. eig f64
        var s_eig = Samples(String("linalg.eig.f64.", n), TOL_EIG)
        for _ in range(warm):
            _ = eig(a_gen)
        for _ in range(iters_heavy):
            var t0 = now_ns()
            var out = eig(a_gen)
            var t1 = now_ns()
            s_eig.add(t1 - t0, _sum_abs_c128(out.eigenvalues))
        s_eig.report()

        # 11. lstsq (2N x N) f64
        var s_ls = Samples(String("linalg.lstsq.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = lstsq(a_ls, b_ls)
        for _ in range(iters_heavy):
            var t0 = now_ns()
            var out = lstsq(a_ls, b_ls)
            var t1 = now_ns()
            s_ls.add(t1 - t0, _sum_abs_f64(out.x))
        s_ls.report()

        # 12. norm (fro) f64 & f32
        var s_n64 = Samples(String("linalg.norm.f64.", n), TOL_F64)
        for _ in range(warm):
            _ = norm(a_gen)
        for _ in range(iters):
            var t0 = now_ns()
            var out = norm(a_gen)
            var t1 = now_ns()
            s_n64.add(t1 - t0, out.item_as[DType.float64]())
        s_n64.report()

        var s_n32 = Samples(String("linalg.norm.f32.", n), TOL_F32)
        for _ in range(warm):
            _ = norm(a32)
        for _ in range(iters):
            var t0 = now_ns()
            var out = norm(a32)
            var t1 = now_ns()
            s_n32.add(t1 - t0, Float64(out.item_as[DType.float32]()))
        s_n32.report()
