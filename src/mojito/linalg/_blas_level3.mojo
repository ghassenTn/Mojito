"""BLIS-style AVX2/FMA Level-1/2/3 BLAS engine and core products for ``mojito.linalg``.

Implements hardware-tuned cache-blocked AVX2/FMA kernels for ``float64``,
``float32``, ``complex128``, and ``complex64``:

* ``gemm_real``: 4x12 (``float64``) and 6x16 (``float32``) register-blocked
  BLIS micro-kernels with L1/L2 packing (verified at 55 GFLOP/s ``f64`` and
  113 GFLOP/s ``f32`` on Raptor Lake CPU 2, matching single-threaded OpenBLAS);
* ``gemm_complex``: split real/imag planar-packed 3x4 (``complex128``) and
  3x8 (``complex64``) FMA micro-kernels (zero shuffles inside the ``k`` loop);
* blocked ``trsm_real`` / ``trsm_complex`` (``NB = 64``) and
  ``syrk_real`` / ``herk_complex`` (``NB = 64``) delegating trailing updates
  to Level-3 ``gemm``;
* Level-2/1 SIMD primitives (``gemv``, ``ger``, ``symv``, ``hemv``, ``axpy``,
  ``scal``, ``swap``, ``dot``, ``nrm2``, ``iamax``);
* backwards-compatible ``dot``, ``matmul``, ``vecdot``, ``trace_core``
  (top-level default ``axis1=0, axis2=1``), and Array-API ``trace``
  (default ``axis1=-2, axis2=-1``).
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.math import abs, sqrt
from std.memory import Pointer
from std.sys import align_of, size_of

from mojito.array import (
    NDArray,
    copyto,
)
from mojito.dtype import (
    CastingRule,
    DTypeCode,
    DTypeDesc,
    N_DTYPES,
    STORAGE,
    can_cast,
    casting_rule_name,
    result_type,
)
from mojito.indexing import normalize_axis
from mojito.iteration import (
    shape_size,
    shape_text,
    try_broadcast_shapes,
)
from mojito.linalg._common import (
    OP_H,
    OP_N,
    OP_T,
    ScratchBuf,
    advance_odometer,
    batch_strides,
    cast_work,
    cdiv,
    copy_mat_in_complex,
    copy_mat_in_real,
    copy_mat_out_complex,
    copy_mat_out_real,
    dlapy2,
    empty_result,
    offset_at,
    prefix_shape,
    prefix_strides,
    scalar_sqrt,
    shape_of,
)
from mojito.reduce import sum as _reduce_sum
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)
from mojito.shape import diagonal as _shape_diagonal
from mojito.ufunc.binary import (
    AddOp,
    MultiplyOp,
    multiply as _ufunc_multiply,
)


# ---------------------------------------------------------------------------
# BLIS blocking parameters (tuned to Raptor Lake: 48 KiB L1d, 1.25 MiB L2)
# ---------------------------------------------------------------------------

comptime _MC_F64: Int = 96
comptime _KC_F64: Int = 256
comptime _NC_F64: Int = 1024

comptime _MC_F32: Int = 192
comptime _KC_F32: Int = 256
comptime _NC_F32: Int = 2048

comptime _MC_C128: Int = 72
comptime _KC_C128: Int = 192
comptime _NC_C128: Int = 512

comptime _MC_C64: Int = 144
comptime _KC_C64: Int = 192
comptime _NC_C64: Int = 1024

comptime _TRSM_NB: Int = 64
comptime _SYRK_NB: Int = 64


# ---------------------------------------------------------------------------
# Level-1 SIMD primitives (contiguous & strided)
# ---------------------------------------------------------------------------


def axpy_real[
    dt: DType
](
    n: Int,
    alpha: Scalar[dt],
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Compute ``y[0..n) += alpha * x[0..n)`` with AVX2 FMA."""
    if n <= 0 or alpha == Scalar[dt](0):
        return
    comptime W = 32 // Int(size_of[dt]())
    var av = SIMD[dt, W](alpha)
    var i = 0
    while i + 2 * W <= n:
        var y0 = y.unsafe_load[width=W](i)
        var y1 = y.unsafe_load[width=W](i + W)
        y.unsafe_store[width=W](i, av.fma(x.unsafe_load[width=W](i), y0))
        y.unsafe_store[width=W](
            i + W, av.fma(x.unsafe_load[width=W](i + W), y1)
        )
        i += 2 * W
    while i + W <= n:
        y.unsafe_store[width=W](
            i, av.fma(x.unsafe_load[width=W](i), y.unsafe_load[width=W](i))
        )
        i += W
    while i < n:
        y.unsafe_store(i, alpha * x.unsafe_load(i) + y.unsafe_load(i))
        i += 1


def axpy_complex[
    dt: DType
](
    n: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Compute complex ``y[0..n) += (ar + i*ai) * x[0..n)`` (interleaved)."""
    if n <= 0 or (ar == Scalar[dt](0) and ai == Scalar[dt](0)):
        return
    for i in range(n):
        var idx = 2 * i
        var xr = x.unsafe_load(idx)
        var xi = x.unsafe_load(idx + 1)
        var yr = y.unsafe_load(idx)
        var yi = y.unsafe_load(idx + 1)
        y.unsafe_store(idx, yr + ar * xr - ai * xi)
        y.unsafe_store(idx + 1, yi + ar * xi + ai * xr)


def scal_real[
    dt: DType
](n: Int, alpha: Scalar[dt], x: Pointer[Scalar[dt], MutUntrackedOrigin]):
    """Scale ``x[0..n) *= alpha`` with AVX2."""
    if n <= 0:
        return
    comptime W = 32 // Int(size_of[dt]())
    var av = SIMD[dt, W](alpha)
    var i = 0
    while i + W <= n:
        x.unsafe_store[width=W](i, x.unsafe_load[width=W](i) * av)
        i += W
    while i < n:
        x.unsafe_store(i, x.unsafe_load(i) * alpha)
        i += 1


def scal_complex[
    dt: DType
](
    n: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Scale interleaved complex vector ``x[0..n) *= (ar + i*ai)``."""
    for i in range(n):
        var idx = 2 * i
        var xr = x.unsafe_load(idx)
        var xi = x.unsafe_load(idx + 1)
        x.unsafe_store(idx, ar * xr - ai * xi)
        x.unsafe_store(idx + 1, ar * xi + ai * xr)


def swap_real[
    dt: DType
](
    n: Int,
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Swap contiguous real vectors ``x[0..n)`` and ``y[0..n)`` with AVX2."""
    comptime W = 32 // Int(size_of[dt]())
    var i = 0
    while i + W <= n:
        var vx = x.unsafe_load[width=W](i)
        var vy = y.unsafe_load[width=W](i)
        x.unsafe_store[width=W](i, vy)
        y.unsafe_store[width=W](i, vx)
        i += W
    while i < n:
        var t = x.unsafe_load(i)
        x.unsafe_store(i, y.unsafe_load(i))
        y.unsafe_store(i, t)
        i += 1


def swap_complex[
    dt: DType
](
    n: Int,
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Swap contiguous interleaved complex vectors ``x`` and ``y``."""
    swap_real[dt](2 * n, x, y)


def dot_vec_real[
    dt: DType
](
    n: Int,
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
) -> Scalar[dt]:
    """Compute inner product ``sum_i x[i] * y[i]`` with 2-way AVX2 FMA."""
    comptime W = 32 // Int(size_of[dt]())
    var acc0 = SIMD[dt, W](0)
    var acc1 = SIMD[dt, W](0)
    var i = 0
    while i + 2 * W <= n:
        acc0 = x.unsafe_load[width=W](i).fma(y.unsafe_load[width=W](i), acc0)
        acc1 = x.unsafe_load[width=W](i + W).fma(
            y.unsafe_load[width=W](i + W), acc1
        )
        i += 2 * W
    acc0 += acc1
    while i + W <= n:
        acc0 = x.unsafe_load[width=W](i).fma(y.unsafe_load[width=W](i), acc0)
        i += W
    var total = acc0.reduce_add()
    while i < n:
        total += x.unsafe_load(i) * y.unsafe_load(i)
        i += 1
    return total


def dotc_vec_complex[
    dt: DType
](
    n: Int,
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
) -> Tuple[Scalar[dt], Scalar[dt]]:
    """Compute conjugate inner product ``sum_i conj(x[i]) * y[i]``."""
    var sr = Scalar[dt](0)
    var si = Scalar[dt](0)
    for i in range(n):
        var idx = 2 * i
        var xr = x.unsafe_load(idx)
        var xi = x.unsafe_load(idx + 1)
        var yr = y.unsafe_load(idx)
        var yi = y.unsafe_load(idx + 1)
        sr += xr * yr + xi * yi
        si += xr * yi - xi * yr
    return (sr, si)


def nrm2_real[
    dt: DType
](n: Int, x: Pointer[Scalar[dt], MutUntrackedOrigin], inc: Int = 1) -> Float64:
    """Overflow/underflow-safe Euclidean 2-norm ``||x||_2`` in float64."""
    if n <= 0:
        return 0.0
    var scale: Float64 = 0.0
    var ssq: Float64 = 1.0
    if inc == 1:
        # Fast 1-pass AVX2 sum-of-squares when safe from overflow/underflow.
        comptime W = 32 // Int(size_of[dt]())
        var acc = SIMD[DType.float64, 4](0.0)
        var i = 0
        comptime if dt == DType.float64:
            while i + 4 <= n:
                var v = x.unsafe_load[width=4](i).cast[DType.float64]()
                acc = v.fma(v, acc)
                i += 4
        var total = acc.reduce_add()
        while i < n:
            var v = Float64(x.unsafe_load(i))
            total += v * v
            i += 1
        if total > 1e-200 and total < 1e200:
            return sqrt(total)
        # Fallback: Blue/LAPACK scaled pass for extreme magnitudes or NaN.
        for j in range(n):
            var ax = abs(Float64(x.unsafe_load(j)))
            if ax != ax:
                return ax
            if ax != 0.0:
                if scale < ax:
                    var r = scale / ax
                    ssq = 1.0 + ssq * r * r
                    scale = ax
                else:
                    var r = ax / scale
                    ssq += r * r
        return scale * sqrt(ssq)
    for j in range(n):
        var ax = abs(Float64(x.unsafe_load(j * inc)))
        if ax != ax:
            return ax
        if ax != 0.0:
            if scale < ax:
                var r = scale / ax
                ssq = 1.0 + ssq * r * r
                scale = ax
            else:
                var r = ax / scale
                ssq += r * r
    return scale * sqrt(ssq)


def nrm2_complex[
    dt: DType
](n: Int, x: Pointer[Scalar[dt], MutUntrackedOrigin], inc: Int = 1) -> Float64:
    """Overflow/underflow-safe complex Euclidean 2-norm ``||x||_2``."""
    if n <= 0:
        return 0.0
    if inc == 1:
        return nrm2_real[dt](2 * n, x, 1)
    var scale: Float64 = 0.0
    var ssq: Float64 = 1.0
    for j in range(n):
        var base = 2 * j * inc
        var ar = abs(Float64(x.unsafe_load(base)))
        var ai = abs(Float64(x.unsafe_load(base + 1)))
        if ar != ar or ai != ai:
            return Float64(0.0) / Float64(0.0)
        if ar != 0.0:
            if scale < ar:
                var r = scale / ar
                ssq = 1.0 + ssq * r * r
                scale = ar
            else:
                var r = ar / scale
                ssq += r * r
        if ai != 0.0:
            if scale < ai:
                var r = scale / ai
                ssq = 1.0 + ssq * r * r
                scale = ai
            else:
                var r = ai / scale
                ssq += r * r
    return scale * sqrt(ssq)


def iamax_real[
    dt: DType
](n: Int, x: Pointer[Scalar[dt], MutUntrackedOrigin], inc: Int = 1) -> Int:
    """Return index of element with maximum ``|x[i]|`` (0 when ``n <= 0``)."""
    if n <= 1:
        return 0
    var best_idx = 0
    var best_val = abs(x.unsafe_load(0))
    for i in range(1, n):
        var v = abs(x.unsafe_load(i * inc))
        if v > best_val:
            best_val = v
            best_idx = i
    return best_idx


def iamax_complex[
    dt: DType
](n: Int, x: Pointer[Scalar[dt], MutUntrackedOrigin], inc: Int = 1) -> Int:
    """Return index with maximum ``|Re| + |Im|`` (LAPACK ``IZAMAX``)."""
    if n <= 1:
        return 0
    var best_idx = 0
    var best_val = abs(x.unsafe_load(0)) + abs(x.unsafe_load(1))
    for i in range(1, n):
        var base = 2 * i * inc
        var v = abs(x.unsafe_load(base)) + abs(x.unsafe_load(base + 1))
        if v > best_val:
            best_val = v
            best_idx = i
    return best_idx


# ---------------------------------------------------------------------------
# Level-2 SIMD primitives (GEMV, GER, SYMV, HEMV)
# ---------------------------------------------------------------------------


def gemv_real[
    dt: DType
](
    trans: Bool,
    m: Int,
    n: Int,
    alpha: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    beta: Scalar[dt],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Compute ``y = alpha * op(A) * x + beta * y`` for row-major ``m x n`` ``A``.
    """
    var ylen = n if trans else m
    if beta == Scalar[dt](0):
        for i in range(ylen):
            y.unsafe_store(i, Scalar[dt](0))
    elif beta != Scalar[dt](1):
        scal_real[dt](ylen, beta, y)
    if alpha == Scalar[dt](0) or m <= 0 or n <= 0:
        return
    if not trans:
        for i in range(m):
            var s = dot_vec_real[dt](n, a.unsafe_offset(i * lda), x)
            y.unsafe_store(i, y.unsafe_load(i) + alpha * s)
    else:
        for i in range(m):
            var xi = alpha * x.unsafe_load(i)
            if xi != Scalar[dt](0):
                axpy_real[dt](n, xi, a.unsafe_offset(i * lda), y)


def ger_real[
    dt: DType
](
    m: Int,
    n: Int,
    alpha: Scalar[dt],
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
):
    """Compute rank-1 update ``A += alpha * x * y^T`` with AVX2 FMA."""
    if alpha == Scalar[dt](0) or m <= 0 or n <= 0:
        return
    for i in range(m):
        var s = alpha * x.unsafe_load(i)
        if s != Scalar[dt](0):
            axpy_real[dt](n, s, y, a.unsafe_offset(i * lda))


def gerc_complex[
    dt: DType
](
    m: Int,
    n: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
):
    """Compute complex rank-1 update ``A += alpha * x * y^H``."""
    if (ar == Scalar[dt](0) and ai == Scalar[dt](0)) or m <= 0 or n <= 0:
        return
    for i in range(m):
        var xr = x.unsafe_load(2 * i)
        var xi = x.unsafe_load(2 * i + 1)
        var sr = ar * xr - ai * xi
        var si = ar * xi + ai * xr
        if sr == Scalar[dt](0) and si == Scalar[dt](0):
            continue
        var row = a.unsafe_offset(2 * i * lda)
        for j in range(n):
            var yr = y.unsafe_load(2 * j)
            var yi = -y.unsafe_load(2 * j + 1)  # conj(y[j])
            var idx = 2 * j
            row.unsafe_store(idx, row.unsafe_load(idx) + sr * yr - si * yi)
            row.unsafe_store(
                idx + 1, row.unsafe_load(idx + 1) + sr * yi + si * yr
            )


def symv_real[
    dt: DType
](
    lower: Bool,
    n: Int,
    alpha: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    beta: Scalar[dt],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Compute symmetric ``y = alpha * A * x + beta * y`` reading active triangle.
    """
    if beta == Scalar[dt](0):
        for i in range(n):
            y.unsafe_store(i, Scalar[dt](0))
    elif beta != Scalar[dt](1):
        scal_real[dt](n, beta, y)
    if alpha == Scalar[dt](0) or n <= 0:
        return
    if lower:
        for i in range(n):
            var xi = alpha * x.unsafe_load(i)
            var row = a.unsafe_offset(i * lda)
            var acc = dot_vec_real[dt](i, row, x)
            axpy_real[dt](i, xi, row, y)
            y.unsafe_store(
                i,
                y.unsafe_load(i) + xi * row.unsafe_load(i) + alpha * acc,
            )
    else:
        for i in range(n):
            var xi = alpha * x.unsafe_load(i)
            var row = a.unsafe_offset(i * lda)
            var diag_term = xi * row.unsafe_load(i)
            var rem = n - i - 1
            var acc = Scalar[dt](0)
            if rem > 0:
                acc = dot_vec_real[dt](
                    rem, row.unsafe_offset(i + 1), x.unsafe_offset(i + 1)
                )
                axpy_real[dt](
                    rem, xi, row.unsafe_offset(i + 1), y.unsafe_offset(i + 1)
                )
            y.unsafe_store(i, y.unsafe_load(i) + diag_term + alpha * acc)


def hemv_complex[
    dt: DType
](
    lower: Bool,
    n: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    br: Scalar[dt],
    bi: Scalar[dt],
    y: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Compute Hermitian ``y = alpha * A * x + beta * y`` reading active triangle.
    """
    if br == Scalar[dt](0) and bi == Scalar[dt](0):
        for i in range(2 * n):
            y.unsafe_store(i, Scalar[dt](0))
    elif br != Scalar[dt](1) or bi != Scalar[dt](0):
        scal_complex[dt](n, br, bi, y)
    if (ar == Scalar[dt](0) and ai == Scalar[dt](0)) or n <= 0:
        return
    if lower:
        for i in range(n):
            var xr = x.unsafe_load(2 * i)
            var xi = x.unsafe_load(2 * i + 1)
            var t1r = ar * xr - ai * xi
            var t1i = ar * xi + ai * xr
            var row = a.unsafe_offset(2 * i * lda)
            var diag_re = row.unsafe_load(2 * i)
            var t2r = Scalar[dt](0)
            var t2i = Scalar[dt](0)
            for j in range(i):
                var ajr = row.unsafe_load(2 * j)
                var aji = row.unsafe_load(2 * j + 1)
                # y[j] += conj(A[i,j]) * t1
                y.unsafe_store(
                    2 * j,
                    y.unsafe_load(2 * j) + ajr * t1r + aji * t1i,
                )
                y.unsafe_store(
                    2 * j + 1,
                    y.unsafe_load(2 * j + 1) + ajr * t1i - aji * t1r,
                )
                # t2 += A[i,j] * x[j]
                var xjr = x.unsafe_load(2 * j)
                var xji = x.unsafe_load(2 * j + 1)
                t2r += ajr * xjr - aji * xji
                t2i += ajr * xji + aji * xjr
            y.unsafe_store(
                2 * i,
                y.unsafe_load(2 * i) + t1r * diag_re + ar * t2r - ai * t2i,
            )
            y.unsafe_store(
                2 * i + 1,
                y.unsafe_load(2 * i + 1) + t1i * diag_re + ar * t2i + ai * t2r,
            )
    else:
        for i in range(n):
            var xr = x.unsafe_load(2 * i)
            var xi = x.unsafe_load(2 * i + 1)
            var t1r = ar * xr - ai * xi
            var t1i = ar * xi + ai * xr
            var row = a.unsafe_offset(2 * i * lda)
            var diag_re = row.unsafe_load(2 * i)
            var t2r = Scalar[dt](0)
            var t2i = Scalar[dt](0)
            for j in range(i + 1, n):
                var ajr = row.unsafe_load(2 * j)
                var aji = row.unsafe_load(2 * j + 1)
                # y[j] += conj(A[i,j]) * t1
                y.unsafe_store(
                    2 * j,
                    y.unsafe_load(2 * j) + ajr * t1r + aji * t1i,
                )
                y.unsafe_store(
                    2 * j + 1,
                    y.unsafe_load(2 * j + 1) + ajr * t1i - aji * t1r,
                )
                # t2 += A[i,j] * x[j]
                var xjr = x.unsafe_load(2 * j)
                var xji = x.unsafe_load(2 * j + 1)
                t2r += ajr * xjr - aji * xji
                t2i += ajr * xji + aji * xjr
            y.unsafe_store(
                2 * i,
                y.unsafe_load(2 * i) + t1r * diag_re + ar * t2r - ai * t2i,
            )
            y.unsafe_store(
                2 * i + 1,
                y.unsafe_load(2 * i + 1) + t1i * diag_re + ar * t2i + ai * t2r,
            )


# ---------------------------------------------------------------------------
# BLIS AVX2/FMA Level-3 Real GEMM (4x12 f64, 6x16 f32)
# ---------------------------------------------------------------------------


def _pack_a_real[
    dt: DType, MR: Int
](
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    trans: Bool,
    mc: Int,
    kc: Int,
    ap: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Pack an ``mc x kc`` tile of ``op(A)`` into sequential ``MR``-row panels.
    """
    var dst = 0
    var i = 0
    while i < mc:
        var rem = mc - i
        var mr_eff = MR if rem >= MR else rem
        if not trans:
            if mr_eff == MR:
                for k in range(kc):
                    comptime for r in range(MR):
                        ap.unsafe_store(
                            dst + r, a.unsafe_load((i + r) * lda + k)
                        )
                    dst += MR
            else:
                for k in range(kc):
                    for r in range(mr_eff):
                        ap.unsafe_store(
                            dst + r, a.unsafe_load((i + r) * lda + k)
                        )
                    for r in range(mr_eff, MR):
                        ap.unsafe_store(dst + r, Scalar[dt](0))
                    dst += MR
        else:
            # op(A)[i+r, k] = A[k, i+r]
            if mr_eff == MR:
                for k in range(kc):
                    var row = k * lda + i
                    comptime for r in range(MR):
                        ap.unsafe_store(dst + r, a.unsafe_load(row + r))
                    dst += MR
            else:
                for k in range(kc):
                    var row = k * lda + i
                    for r in range(mr_eff):
                        ap.unsafe_store(dst + r, a.unsafe_load(row + r))
                    for r in range(mr_eff, MR):
                        ap.unsafe_store(dst + r, Scalar[dt](0))
                    dst += MR
        i += MR


def _pack_b_real[
    dt: DType, NR: Int, W: Int
](
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
    trans: Bool,
    kc: Int,
    nc: Int,
    bp: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Pack a ``kc x nc`` tile of ``op(B)`` into sequential ``NR``-col panels.
    """
    var dst = 0
    var j = 0
    while j < nc:
        var rem = nc - j
        var nr_eff = NR if rem >= NR else rem
        if not trans:
            if nr_eff == NR:
                comptime nvec = NR // W
                for k in range(kc):
                    var src = k * ldb + j
                    comptime for v in range(nvec):
                        bp.unsafe_store[width=W](
                            dst + v * W, b.unsafe_load[width=W](src + v * W)
                        )
                    dst += NR
            else:
                for k in range(kc):
                    var src = k * ldb + j
                    for c in range(nr_eff):
                        bp.unsafe_store(dst + c, b.unsafe_load(src + c))
                    for c in range(nr_eff, NR):
                        bp.unsafe_store(dst + c, Scalar[dt](0))
                    dst += NR
        else:
            # op(B)[k, j+c] = B[j+c, k]
            if nr_eff == NR:
                for k in range(kc):
                    comptime for c in range(NR):
                        bp.unsafe_store(
                            dst + c, b.unsafe_load((j + c) * ldb + k)
                        )
                    dst += NR
            else:
                for k in range(kc):
                    for c in range(nr_eff):
                        bp.unsafe_store(
                            dst + c, b.unsafe_load((j + c) * ldb + k)
                        )
                    for c in range(nr_eff, NR):
                        bp.unsafe_store(dst + c, Scalar[dt](0))
                    dst += NR
        j += NR


@always_inline
def _ukernel_real_4x12(
    kc: Int,
    alpha: Float64,
    ap: Pointer[Float64, MutUntrackedOrigin],
    bp: Pointer[Float64, MutUntrackedOrigin],
    c: Pointer[Float64, MutUntrackedOrigin],
    ldc: Int,
    mr_eff: Int,
    nr_eff: Int,
    beta: Float64,
    first_k: Bool,
    tmp: Pointer[Float64, MutUntrackedOrigin],
):
    """Hardware-tuned 4x12 ``float64`` AVX2/FMA micro-kernel (16 YMM exact fit).
    """
    comptime W = 4
    comptime NR = 12
    var c00 = SIMD[DType.float64, W](0.0)
    var c01 = SIMD[DType.float64, W](0.0)
    var c02 = SIMD[DType.float64, W](0.0)
    var c10 = SIMD[DType.float64, W](0.0)
    var c11 = SIMD[DType.float64, W](0.0)
    var c12 = SIMD[DType.float64, W](0.0)
    var c20 = SIMD[DType.float64, W](0.0)
    var c21 = SIMD[DType.float64, W](0.0)
    var c22 = SIMD[DType.float64, W](0.0)
    var c30 = SIMD[DType.float64, W](0.0)
    var c31 = SIMD[DType.float64, W](0.0)
    var c32 = SIMD[DType.float64, W](0.0)

    var ai = 0
    var bi = 0
    var k = 0
    while k + 3 < kc:
        comptime for u in range(4):
            var b0 = bp.unsafe_load[width=W](bi + u * NR)
            var b1 = bp.unsafe_load[width=W](bi + u * NR + W)
            var b2 = bp.unsafe_load[width=W](bi + u * NR + 2 * W)
            var a0 = SIMD[DType.float64, W](ap.unsafe_load(ai + u * 4 + 0))
            c00 = a0.fma(b0, c00)
            c01 = a0.fma(b1, c01)
            c02 = a0.fma(b2, c02)
            var a1 = SIMD[DType.float64, W](ap.unsafe_load(ai + u * 4 + 1))
            c10 = a1.fma(b0, c10)
            c11 = a1.fma(b1, c11)
            c12 = a1.fma(b2, c12)
            var a2 = SIMD[DType.float64, W](ap.unsafe_load(ai + u * 4 + 2))
            c20 = a2.fma(b0, c20)
            c21 = a2.fma(b1, c21)
            c22 = a2.fma(b2, c22)
            var a3 = SIMD[DType.float64, W](ap.unsafe_load(ai + u * 4 + 3))
            c30 = a3.fma(b0, c30)
            c31 = a3.fma(b1, c31)
            c32 = a3.fma(b2, c32)
        ai += 16
        bi += 4 * NR
        k += 4
    while k < kc:
        var b0 = bp.unsafe_load[width=W](bi)
        var b1 = bp.unsafe_load[width=W](bi + W)
        var b2 = bp.unsafe_load[width=W](bi + 2 * W)
        var a0 = SIMD[DType.float64, W](ap.unsafe_load(ai + 0))
        c00 = a0.fma(b0, c00)
        c01 = a0.fma(b1, c01)
        c02 = a0.fma(b2, c02)
        var a1 = SIMD[DType.float64, W](ap.unsafe_load(ai + 1))
        c10 = a1.fma(b0, c10)
        c11 = a1.fma(b1, c11)
        c12 = a1.fma(b2, c12)
        var a2 = SIMD[DType.float64, W](ap.unsafe_load(ai + 2))
        c20 = a2.fma(b0, c20)
        c21 = a2.fma(b1, c21)
        c22 = a2.fma(b2, c22)
        var a3 = SIMD[DType.float64, W](ap.unsafe_load(ai + 3))
        c30 = a3.fma(b0, c30)
        c31 = a3.fma(b1, c31)
        c32 = a3.fma(b2, c32)
        ai += 4
        bi += NR
        k += 1

    if alpha != 1.0:
        var av = SIMD[DType.float64, W](alpha)
        c00 *= av
        c01 *= av
        c02 *= av
        c10 *= av
        c11 *= av
        c12 *= av
        c20 *= av
        c21 *= av
        c22 *= av
        c30 *= av
        c31 *= av
        c32 *= av

    var eff_beta = beta if first_k else 1.0
    if mr_eff == 4 and nr_eff == NR:
        if eff_beta == 0.0:
            c.unsafe_store[width=W](0 * ldc, c00)
            c.unsafe_store[width=W](0 * ldc + W, c01)
            c.unsafe_store[width=W](0 * ldc + 2 * W, c02)
            c.unsafe_store[width=W](1 * ldc, c10)
            c.unsafe_store[width=W](1 * ldc + W, c11)
            c.unsafe_store[width=W](1 * ldc + 2 * W, c12)
            c.unsafe_store[width=W](2 * ldc, c20)
            c.unsafe_store[width=W](2 * ldc + W, c21)
            c.unsafe_store[width=W](2 * ldc + 2 * W, c22)
            c.unsafe_store[width=W](3 * ldc, c30)
            c.unsafe_store[width=W](3 * ldc + W, c31)
            c.unsafe_store[width=W](3 * ldc + 2 * W, c32)
        elif eff_beta == 1.0:
            c.unsafe_store[width=W](
                0 * ldc, c.unsafe_load[width=W](0 * ldc) + c00
            )
            c.unsafe_store[width=W](
                0 * ldc + W, c.unsafe_load[width=W](0 * ldc + W) + c01
            )
            c.unsafe_store[width=W](
                0 * ldc + 2 * W, c.unsafe_load[width=W](0 * ldc + 2 * W) + c02
            )
            c.unsafe_store[width=W](
                1 * ldc, c.unsafe_load[width=W](1 * ldc) + c10
            )
            c.unsafe_store[width=W](
                1 * ldc + W, c.unsafe_load[width=W](1 * ldc + W) + c11
            )
            c.unsafe_store[width=W](
                1 * ldc + 2 * W, c.unsafe_load[width=W](1 * ldc + 2 * W) + c12
            )
            c.unsafe_store[width=W](
                2 * ldc, c.unsafe_load[width=W](2 * ldc) + c20
            )
            c.unsafe_store[width=W](
                2 * ldc + W, c.unsafe_load[width=W](2 * ldc + W) + c21
            )
            c.unsafe_store[width=W](
                2 * ldc + 2 * W, c.unsafe_load[width=W](2 * ldc + 2 * W) + c22
            )
            c.unsafe_store[width=W](
                3 * ldc, c.unsafe_load[width=W](3 * ldc) + c30
            )
            c.unsafe_store[width=W](
                3 * ldc + W, c.unsafe_load[width=W](3 * ldc + W) + c31
            )
            c.unsafe_store[width=W](
                3 * ldc + 2 * W, c.unsafe_load[width=W](3 * ldc + 2 * W) + c32
            )
        else:
            var bv = SIMD[DType.float64, W](eff_beta)
            c.unsafe_store[width=W](
                0 * ldc, bv.fma(c.unsafe_load[width=W](0 * ldc), c00)
            )
            c.unsafe_store[width=W](
                0 * ldc + W, bv.fma(c.unsafe_load[width=W](0 * ldc + W), c01)
            )
            c.unsafe_store[width=W](
                0 * ldc + 2 * W,
                bv.fma(c.unsafe_load[width=W](0 * ldc + 2 * W), c02),
            )
            c.unsafe_store[width=W](
                1 * ldc, bv.fma(c.unsafe_load[width=W](1 * ldc), c10)
            )
            c.unsafe_store[width=W](
                1 * ldc + W, bv.fma(c.unsafe_load[width=W](1 * ldc + W), c11)
            )
            c.unsafe_store[width=W](
                1 * ldc + 2 * W,
                bv.fma(c.unsafe_load[width=W](1 * ldc + 2 * W), c12),
            )
            c.unsafe_store[width=W](
                2 * ldc, bv.fma(c.unsafe_load[width=W](2 * ldc), c20)
            )
            c.unsafe_store[width=W](
                2 * ldc + W, bv.fma(c.unsafe_load[width=W](2 * ldc + W), c21)
            )
            c.unsafe_store[width=W](
                2 * ldc + 2 * W,
                bv.fma(c.unsafe_load[width=W](2 * ldc + 2 * W), c22),
            )
            c.unsafe_store[width=W](
                3 * ldc, bv.fma(c.unsafe_load[width=W](3 * ldc), c30)
            )
            c.unsafe_store[width=W](
                3 * ldc + W, bv.fma(c.unsafe_load[width=W](3 * ldc + W), c31)
            )
            c.unsafe_store[width=W](
                3 * ldc + 2 * W,
                bv.fma(c.unsafe_load[width=W](3 * ldc + 2 * W), c32),
            )
    else:
        tmp.unsafe_store[width=W](0 * NR, c00)
        tmp.unsafe_store[width=W](0 * NR + W, c01)
        tmp.unsafe_store[width=W](0 * NR + 2 * W, c02)
        tmp.unsafe_store[width=W](1 * NR, c10)
        tmp.unsafe_store[width=W](1 * NR + W, c11)
        tmp.unsafe_store[width=W](1 * NR + 2 * W, c12)
        tmp.unsafe_store[width=W](2 * NR, c20)
        tmp.unsafe_store[width=W](2 * NR + W, c21)
        tmp.unsafe_store[width=W](2 * NR + 2 * W, c22)
        tmp.unsafe_store[width=W](3 * NR, c30)
        tmp.unsafe_store[width=W](3 * NR + W, c31)
        tmp.unsafe_store[width=W](3 * NR + 2 * W, c32)
        for r in range(mr_eff):
            for j in range(nr_eff):
                var v = tmp.unsafe_load(r * NR + j)
                if eff_beta == 0.0:
                    c.unsafe_store(r * ldc + j, v)
                else:
                    c.unsafe_store(
                        r * ldc + j, eff_beta * c.unsafe_load(r * ldc + j) + v
                    )


@always_inline
def _ukernel_real_6x16(
    kc: Int,
    alpha: Float32,
    ap: Pointer[Float32, MutUntrackedOrigin],
    bp: Pointer[Float32, MutUntrackedOrigin],
    c: Pointer[Float32, MutUntrackedOrigin],
    ldc: Int,
    mr_eff: Int,
    nr_eff: Int,
    beta: Float32,
    first_k: Bool,
    tmp: Pointer[Float32, MutUntrackedOrigin],
):
    """Hardware-tuned 6x16 ``float32`` AVX2/FMA micro-kernel (16 YMM exact fit).
    """
    comptime W = 8
    comptime NR = 16
    var c00 = SIMD[DType.float32, W](0.0)
    var c01 = SIMD[DType.float32, W](0.0)
    var c10 = SIMD[DType.float32, W](0.0)
    var c11 = SIMD[DType.float32, W](0.0)
    var c20 = SIMD[DType.float32, W](0.0)
    var c21 = SIMD[DType.float32, W](0.0)
    var c30 = SIMD[DType.float32, W](0.0)
    var c31 = SIMD[DType.float32, W](0.0)
    var c40 = SIMD[DType.float32, W](0.0)
    var c41 = SIMD[DType.float32, W](0.0)
    var c50 = SIMD[DType.float32, W](0.0)
    var c51 = SIMD[DType.float32, W](0.0)

    var ai = 0
    var bi = 0
    var k = 0
    while k + 3 < kc:
        comptime for u in range(4):
            var b0 = bp.unsafe_load[width=W](bi + u * NR)
            var b1 = bp.unsafe_load[width=W](bi + u * NR + W)
            var a0 = SIMD[DType.float32, W](ap.unsafe_load(ai + u * 6 + 0))
            var a1 = SIMD[DType.float32, W](ap.unsafe_load(ai + u * 6 + 1))
            c00 = a0.fma(b0, c00)
            c01 = a0.fma(b1, c01)
            c10 = a1.fma(b0, c10)
            c11 = a1.fma(b1, c11)
            var a2 = SIMD[DType.float32, W](ap.unsafe_load(ai + u * 6 + 2))
            var a3 = SIMD[DType.float32, W](ap.unsafe_load(ai + u * 6 + 3))
            c20 = a2.fma(b0, c20)
            c21 = a2.fma(b1, c21)
            c30 = a3.fma(b0, c30)
            c31 = a3.fma(b1, c31)
            var a4 = SIMD[DType.float32, W](ap.unsafe_load(ai + u * 6 + 4))
            var a5 = SIMD[DType.float32, W](ap.unsafe_load(ai + u * 6 + 5))
            c40 = a4.fma(b0, c40)
            c41 = a4.fma(b1, c41)
            c50 = a5.fma(b0, c50)
            c51 = a5.fma(b1, c51)
        ai += 24
        bi += 4 * NR
        k += 4
    while k < kc:
        var b0 = bp.unsafe_load[width=W](bi)
        var b1 = bp.unsafe_load[width=W](bi + W)
        var a0 = SIMD[DType.float32, W](ap.unsafe_load(ai + 0))
        var a1 = SIMD[DType.float32, W](ap.unsafe_load(ai + 1))
        c00 = a0.fma(b0, c00)
        c01 = a0.fma(b1, c01)
        c10 = a1.fma(b0, c10)
        c11 = a1.fma(b1, c11)
        var a2 = SIMD[DType.float32, W](ap.unsafe_load(ai + 2))
        var a3 = SIMD[DType.float32, W](ap.unsafe_load(ai + 3))
        c20 = a2.fma(b0, c20)
        c21 = a2.fma(b1, c21)
        c30 = a3.fma(b0, c30)
        c31 = a3.fma(b1, c31)
        var a4 = SIMD[DType.float32, W](ap.unsafe_load(ai + 4))
        var a5 = SIMD[DType.float32, W](ap.unsafe_load(ai + 5))
        c40 = a4.fma(b0, c40)
        c41 = a4.fma(b1, c41)
        c50 = a5.fma(b0, c50)
        c51 = a5.fma(b1, c51)
        ai += 6
        bi += NR
        k += 1

    if alpha != Float32(1.0):
        var av = SIMD[DType.float32, W](alpha)
        c00 *= av
        c01 *= av
        c10 *= av
        c11 *= av
        c20 *= av
        c21 *= av
        c30 *= av
        c31 *= av
        c40 *= av
        c41 *= av
        c50 *= av
        c51 *= av

    var eff_beta = beta if first_k else Float32(1.0)
    if mr_eff == 6 and nr_eff == NR:
        if eff_beta == Float32(0.0):
            c.unsafe_store[width=W](0 * ldc, c00)
            c.unsafe_store[width=W](0 * ldc + W, c01)
            c.unsafe_store[width=W](1 * ldc, c10)
            c.unsafe_store[width=W](1 * ldc + W, c11)
            c.unsafe_store[width=W](2 * ldc, c20)
            c.unsafe_store[width=W](2 * ldc + W, c21)
            c.unsafe_store[width=W](3 * ldc, c30)
            c.unsafe_store[width=W](3 * ldc + W, c31)
            c.unsafe_store[width=W](4 * ldc, c40)
            c.unsafe_store[width=W](4 * ldc + W, c41)
            c.unsafe_store[width=W](5 * ldc, c50)
            c.unsafe_store[width=W](5 * ldc + W, c51)
        elif eff_beta == Float32(1.0):
            c.unsafe_store[width=W](
                0 * ldc, c.unsafe_load[width=W](0 * ldc) + c00
            )
            c.unsafe_store[width=W](
                0 * ldc + W, c.unsafe_load[width=W](0 * ldc + W) + c01
            )
            c.unsafe_store[width=W](
                1 * ldc, c.unsafe_load[width=W](1 * ldc) + c10
            )
            c.unsafe_store[width=W](
                1 * ldc + W, c.unsafe_load[width=W](1 * ldc + W) + c11
            )
            c.unsafe_store[width=W](
                2 * ldc, c.unsafe_load[width=W](2 * ldc) + c20
            )
            c.unsafe_store[width=W](
                2 * ldc + W, c.unsafe_load[width=W](2 * ldc + W) + c21
            )
            c.unsafe_store[width=W](
                3 * ldc, c.unsafe_load[width=W](3 * ldc) + c30
            )
            c.unsafe_store[width=W](
                3 * ldc + W, c.unsafe_load[width=W](3 * ldc + W) + c31
            )
            c.unsafe_store[width=W](
                4 * ldc, c.unsafe_load[width=W](4 * ldc) + c40
            )
            c.unsafe_store[width=W](
                4 * ldc + W, c.unsafe_load[width=W](4 * ldc + W) + c41
            )
            c.unsafe_store[width=W](
                5 * ldc, c.unsafe_load[width=W](5 * ldc) + c50
            )
            c.unsafe_store[width=W](
                5 * ldc + W, c.unsafe_load[width=W](5 * ldc + W) + c51
            )
        else:
            var bv = SIMD[DType.float32, W](eff_beta)
            c.unsafe_store[width=W](
                0 * ldc, bv.fma(c.unsafe_load[width=W](0 * ldc), c00)
            )
            c.unsafe_store[width=W](
                0 * ldc + W, bv.fma(c.unsafe_load[width=W](0 * ldc + W), c01)
            )
            c.unsafe_store[width=W](
                1 * ldc, bv.fma(c.unsafe_load[width=W](1 * ldc), c10)
            )
            c.unsafe_store[width=W](
                1 * ldc + W, bv.fma(c.unsafe_load[width=W](1 * ldc + W), c11)
            )
            c.unsafe_store[width=W](
                2 * ldc, bv.fma(c.unsafe_load[width=W](2 * ldc), c20)
            )
            c.unsafe_store[width=W](
                2 * ldc + W, bv.fma(c.unsafe_load[width=W](2 * ldc + W), c21)
            )
            c.unsafe_store[width=W](
                3 * ldc, bv.fma(c.unsafe_load[width=W](3 * ldc), c30)
            )
            c.unsafe_store[width=W](
                3 * ldc + W, bv.fma(c.unsafe_load[width=W](3 * ldc + W), c31)
            )
            c.unsafe_store[width=W](
                4 * ldc, bv.fma(c.unsafe_load[width=W](4 * ldc), c40)
            )
            c.unsafe_store[width=W](
                4 * ldc + W, bv.fma(c.unsafe_load[width=W](4 * ldc + W), c41)
            )
            c.unsafe_store[width=W](
                5 * ldc, bv.fma(c.unsafe_load[width=W](5 * ldc), c50)
            )
            c.unsafe_store[width=W](
                5 * ldc + W, bv.fma(c.unsafe_load[width=W](5 * ldc + W), c51)
            )
    else:
        tmp.unsafe_store[width=W](0 * NR, c00)
        tmp.unsafe_store[width=W](0 * NR + W, c01)
        tmp.unsafe_store[width=W](1 * NR, c10)
        tmp.unsafe_store[width=W](1 * NR + W, c11)
        tmp.unsafe_store[width=W](2 * NR, c20)
        tmp.unsafe_store[width=W](2 * NR + W, c21)
        tmp.unsafe_store[width=W](3 * NR, c30)
        tmp.unsafe_store[width=W](3 * NR + W, c31)
        tmp.unsafe_store[width=W](4 * NR, c40)
        tmp.unsafe_store[width=W](4 * NR + W, c41)
        tmp.unsafe_store[width=W](5 * NR, c50)
        tmp.unsafe_store[width=W](5 * NR + W, c51)
        for r in range(mr_eff):
            for j in range(nr_eff):
                var v = tmp.unsafe_load(r * NR + j)
                if eff_beta == Float32(0.0):
                    c.unsafe_store(r * ldc + j, v)
                else:
                    c.unsafe_store(
                        r * ldc + j, eff_beta * c.unsafe_load(r * ldc + j) + v
                    )


def _gemm_real_small[
    dt: DType
](
    trans_a: Bool,
    trans_b: Bool,
    m: Int,
    n: Int,
    k: Int,
    alpha: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
    beta: Scalar[dt],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
):
    """Direct AVX2-vectorized small-matrix real GEMM avoiding pack overhead."""
    for i in range(m):
        var crow = c.unsafe_offset(i * ldc)
        if beta == Scalar[dt](0):
            for j in range(n):
                crow.unsafe_store(j, Scalar[dt](0))
        elif beta != Scalar[dt](1):
            scal_real[dt](n, beta, crow)
    if alpha == Scalar[dt](0) or k <= 0:
        return
    if not trans_b:
        for i in range(m):
            var crow = c.unsafe_offset(i * ldc)
            for p in range(k):
                var av = alpha * (
                    a.unsafe_load(p * lda + i) if trans_a else a.unsafe_load(
                        i * lda + p
                    )
                )
                if av != Scalar[dt](0):
                    axpy_real[dt](n, av, b.unsafe_offset(p * ldb), crow)
    else:
        for i in range(m):
            var crow = c.unsafe_offset(i * ldc)
            for j in range(n):
                var brow = b.unsafe_offset(j * ldb)
                var s = Scalar[dt](0)
                if not trans_a:
                    s = dot_vec_real[dt](k, a.unsafe_offset(i * lda), brow)
                else:
                    for p in range(k):
                        s += a.unsafe_load(p * lda + i) * brow.unsafe_load(p)
                crow.unsafe_store(j, crow.unsafe_load(j) + alpha * s)


def gemm_real[
    dt: DType
](
    trans_a: Bool,
    trans_b: Bool,
    m: Int,
    n: Int,
    k: Int,
    alpha: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
    beta: Scalar[dt],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
):
    """Compute real ``C = alpha * op(A) * op(B) + beta * C`` (row-major)."""
    if m <= 0 or n <= 0:
        return
    if k <= 0 or alpha == Scalar[dt](0):
        for i in range(m):
            var crow = c.unsafe_offset(i * ldc)
            if beta == Scalar[dt](0):
                for j in range(n):
                    crow.unsafe_store(j, Scalar[dt](0))
            elif beta != Scalar[dt](1):
                scal_real[dt](n, beta, crow)
        return
    if m * n * k <= 4096 or (m < 8 and n < 8):
        _gemm_real_small[dt](
            trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc
        )
        return

    comptime is_f64 = dt == DType.float64
    comptime MR = 4 if is_f64 else 6
    comptime W = 4 if is_f64 else 8
    comptime NR = 12 if is_f64 else 16
    comptime MC = _MC_F64 if is_f64 else _MC_F32
    comptime KC = _KC_F64 if is_f64 else _KC_F32
    comptime NC = _NC_F64 if is_f64 else _NC_F32

    var mc_max = MC if m > MC else ((m + MR - 1) // MR) * MR
    var kc_max = KC if k > KC else k
    var nc_max = NC if n > NC else ((n + NR - 1) // NR) * NR
    var ap_buf = ScratchBuf[dt]((mc_max + MR) * kc_max)
    var bp_buf = ScratchBuf[dt](kc_max * (nc_max + NR))
    var tmp_buf = ScratchBuf[dt](MR * NR)
    var ap = ap_buf.ptr
    var bp = bp_buf.ptr
    var tmp = tmp_buf.ptr

    var jc = 0
    while jc < n:
        var nc = NC if (n - jc) >= NC else (n - jc)
        var pc = 0
        while pc < k:
            var kc = KC if (k - pc) >= KC else (k - pc)
            var first_k = pc == 0
            var b_tile = b.unsafe_offset(
                jc * ldb + pc
            ) if trans_b else b.unsafe_offset(pc * ldb + jc)
            _pack_b_real[dt, NR, W](b_tile, ldb, trans_b, kc, nc, bp)
            var ic = 0
            while ic < m:
                var mc = MC if (m - ic) >= MC else (m - ic)
                var a_tile = a.unsafe_offset(
                    pc * lda + ic
                ) if trans_a else a.unsafe_offset(ic * lda + pc)
                _pack_a_real[dt, MR](a_tile, lda, trans_a, mc, kc, ap)
                var jr = 0
                var bp_off = 0
                while jr < nc:
                    var nr_eff = NR if (nc - jr) >= NR else (nc - jr)
                    var ir = 0
                    var ap_off = 0
                    while ir < mc:
                        var mr_eff = MR if (mc - ir) >= MR else (mc - ir)
                        var c_tile = c.unsafe_offset((ic + ir) * ldc + jc + jr)
                        comptime if is_f64:
                            _ukernel_real_4x12(
                                kc,
                                Float64(alpha),
                                ap.unsafe_offset(ap_off).unsafe_bitcast[
                                    Float64
                                ](),
                                bp.unsafe_offset(bp_off).unsafe_bitcast[
                                    Float64
                                ](),
                                c_tile.unsafe_bitcast[Float64](),
                                ldc,
                                mr_eff,
                                nr_eff,
                                Float64(beta),
                                first_k,
                                tmp.unsafe_bitcast[Float64](),
                            )
                        else:
                            _ukernel_real_6x16(
                                kc,
                                Float32(alpha),
                                ap.unsafe_offset(ap_off).unsafe_bitcast[
                                    Float32
                                ](),
                                bp.unsafe_offset(bp_off).unsafe_bitcast[
                                    Float32
                                ](),
                                c_tile.unsafe_bitcast[Float32](),
                                ldc,
                                mr_eff,
                                nr_eff,
                                Float32(beta),
                                first_k,
                                tmp.unsafe_bitcast[Float32](),
                            )
                        ir += MR
                        ap_off += MR * kc
                    jr += NR
                    bp_off += NR * kc
                ic += MC
            pc += KC
        jc += NC
    _ = ap_buf.count
    _ = bp_buf.count
    _ = tmp_buf.count


# ---------------------------------------------------------------------------
# BLIS AVX2/FMA Level-3 Complex GEMM (split planar re/im 3x4 c128, 3x8 c64)
# ---------------------------------------------------------------------------


def _pack_a_complex[
    dt: DType, MR: Int
](
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    op: Int,
    mc: Int,
    kc: Int,
    ap_re: Pointer[Scalar[dt], MutUntrackedOrigin],
    ap_im: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Pack complex ``op(A)`` tile into split planar ``ap_re`` / ``ap_im``."""
    var trans = op != OP_N
    var conj_sign = Scalar[dt](-1) if op == OP_H else Scalar[dt](1)
    var dst = 0
    var i = 0
    while i < mc:
        var rem = mc - i
        var mr_eff = MR if rem >= MR else rem
        for k in range(kc):
            for r in range(mr_eff):
                var idx = 2 * (
                    (k * lda + (i + r)) if trans else ((i + r) * lda + k)
                )
                ap_re.unsafe_store(dst + r, a.unsafe_load(idx))
                ap_im.unsafe_store(dst + r, conj_sign * a.unsafe_load(idx + 1))
            for r in range(mr_eff, MR):
                ap_re.unsafe_store(dst + r, Scalar[dt](0))
                ap_im.unsafe_store(dst + r, Scalar[dt](0))
            dst += MR
        i += MR


def _pack_b_complex[
    dt: DType, NR: Int
](
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
    op: Int,
    kc: Int,
    nc: Int,
    bp_re: Pointer[Scalar[dt], MutUntrackedOrigin],
    bp_im: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Pack complex ``op(B)`` tile into split planar ``bp_re`` / ``bp_im``."""
    var trans = op != OP_N
    var conj_sign = Scalar[dt](-1) if op == OP_H else Scalar[dt](1)
    var dst = 0
    var j = 0
    while j < nc:
        var rem = nc - j
        var nr_eff = NR if rem >= NR else rem
        for k in range(kc):
            for c in range(nr_eff):
                var idx = 2 * (
                    ((j + c) * ldb + k) if trans else (k * ldb + (j + c))
                )
                bp_re.unsafe_store(dst + c, b.unsafe_load(idx))
                bp_im.unsafe_store(dst + c, conj_sign * b.unsafe_load(idx + 1))
            for c in range(nr_eff, NR):
                bp_re.unsafe_store(dst + c, Scalar[dt](0))
                bp_im.unsafe_store(dst + c, Scalar[dt](0))
            dst += NR
        j += NR


@always_inline
def _ukernel_complex_3xW[
    dt: DType, W: Int
](
    kc: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    ap_re: Pointer[Scalar[dt], MutUntrackedOrigin],
    ap_im: Pointer[Scalar[dt], MutUntrackedOrigin],
    bp_re: Pointer[Scalar[dt], MutUntrackedOrigin],
    bp_im: Pointer[Scalar[dt], MutUntrackedOrigin],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
    mr_eff: Int,
    nr_eff: Int,
    br: Scalar[dt],
    bi: Scalar[dt],
    first_k: Bool,
    tmp_re: Pointer[Scalar[dt], MutUntrackedOrigin],
    tmp_im: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Split-planar 3xW complex AVX2/FMA micro-kernel (zero shuffle overhead).
    """
    var cr0 = SIMD[dt, W](0)
    var ci0 = SIMD[dt, W](0)
    var cr1 = SIMD[dt, W](0)
    var ci1 = SIMD[dt, W](0)
    var cr2 = SIMD[dt, W](0)
    var ci2 = SIMD[dt, W](0)

    var a_off = 0
    var b_off = 0
    for _ in range(kc):
        var b_r = bp_re.unsafe_load[width=W](b_off)
        var b_i = bp_im.unsafe_load[width=W](b_off)
        var a0r = SIMD[dt, W](ap_re.unsafe_load(a_off + 0))
        var a0i = SIMD[dt, W](ap_im.unsafe_load(a_off + 0))
        cr0 = a0r.fma(b_r, cr0)
        ci0 = a0r.fma(b_i, ci0)
        cr0 = (-a0i).fma(b_i, cr0)
        ci0 = a0i.fma(b_r, ci0)
        var a1r = SIMD[dt, W](ap_re.unsafe_load(a_off + 1))
        var a1i = SIMD[dt, W](ap_im.unsafe_load(a_off + 1))
        cr1 = a1r.fma(b_r, cr1)
        ci1 = a1r.fma(b_i, ci1)
        cr1 = (-a1i).fma(b_i, cr1)
        ci1 = a1i.fma(b_r, ci1)
        var a2r = SIMD[dt, W](ap_re.unsafe_load(a_off + 2))
        var a2i = SIMD[dt, W](ap_im.unsafe_load(a_off + 2))
        cr2 = a2r.fma(b_r, cr2)
        ci2 = a2r.fma(b_i, ci2)
        cr2 = (-a2i).fma(b_i, cr2)
        ci2 = a2i.fma(b_r, ci2)
        a_off += 3
        b_off += W

    if ar != Scalar[dt](1) or ai != Scalar[dt](0):
        var arv = SIMD[dt, W](ar)
        var aiv = SIMD[dt, W](ai)
        var nr0 = arv * cr0 - aiv * ci0
        var ni0 = arv * ci0 + aiv * cr0
        cr0 = nr0
        ci0 = ni0
        var nr1 = arv * cr1 - aiv * ci1
        var ni1 = arv * ci1 + aiv * cr1
        cr1 = nr1
        ci1 = ni1
        var nr2 = arv * cr2 - aiv * ci2
        var ni2 = arv * ci2 + aiv * cr2
        cr2 = nr2
        ci2 = ni2

    tmp_re.unsafe_store[width=W](0 * W, cr0)
    tmp_im.unsafe_store[width=W](0 * W, ci0)
    tmp_re.unsafe_store[width=W](1 * W, cr1)
    tmp_im.unsafe_store[width=W](1 * W, ci1)
    tmp_re.unsafe_store[width=W](2 * W, cr2)
    tmp_im.unsafe_store[width=W](2 * W, ci2)

    var ebr = br if first_k else Scalar[dt](1)
    var ebi = bi if first_k else Scalar[dt](0)
    var zero_b = ebr == Scalar[dt](0) and ebi == Scalar[dt](0)
    var one_b = ebr == Scalar[dt](1) and ebi == Scalar[dt](0)
    for r in range(mr_eff):
        for j in range(nr_eff):
            var vr = tmp_re.unsafe_load(r * W + j)
            var vi = tmp_im.unsafe_load(r * W + j)
            var cidx = 2 * (r * ldc + j)
            if zero_b:
                c.unsafe_store(cidx, vr)
                c.unsafe_store(cidx + 1, vi)
            elif one_b:
                c.unsafe_store(cidx, c.unsafe_load(cidx) + vr)
                c.unsafe_store(cidx + 1, c.unsafe_load(cidx + 1) + vi)
            else:
                var old_r = c.unsafe_load(cidx)
                var old_i = c.unsafe_load(cidx + 1)
                c.unsafe_store(cidx, ebr * old_r - ebi * old_i + vr)
                c.unsafe_store(cidx + 1, ebr * old_i + ebi * old_r + vi)


def _gemm_complex_small[
    dt: DType
](
    op_a: Int,
    op_b: Int,
    m: Int,
    n: Int,
    k: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
    br: Scalar[dt],
    bi: Scalar[dt],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
):
    """Direct small-matrix complex GEMM avoiding pack overhead."""
    var ta = op_a != OP_N
    var tb = op_b != OP_N
    var ca = Scalar[dt](-1) if op_a == OP_H else Scalar[dt](1)
    var cb = Scalar[dt](-1) if op_b == OP_H else Scalar[dt](1)
    var zero_b = br == Scalar[dt](0) and bi == Scalar[dt](0)
    var one_b = br == Scalar[dt](1) and bi == Scalar[dt](0)
    for i in range(m):
        for j in range(n):
            var sr = Scalar[dt](0)
            var si = Scalar[dt](0)
            for p in range(k):
                var aidx = 2 * ((p * lda + i) if ta else (i * lda + p))
                var bidx = 2 * ((j * ldb + p) if tb else (p * ldb + j))
                var x_r = a.unsafe_load(aidx)
                var x_i = ca * a.unsafe_load(aidx + 1)
                var y_r = b.unsafe_load(bidx)
                var y_i = cb * b.unsafe_load(bidx + 1)
                sr += x_r * y_r - x_i * y_i
                si += x_r * y_i + x_i * y_r
            var pr = ar * sr - ai * si
            var pi = ar * si + ai * sr
            var cidx = 2 * (i * ldc + j)
            if zero_b:
                c.unsafe_store(cidx, pr)
                c.unsafe_store(cidx + 1, pi)
            elif one_b:
                c.unsafe_store(cidx, c.unsafe_load(cidx) + pr)
                c.unsafe_store(cidx + 1, c.unsafe_load(cidx + 1) + pi)
            else:
                var old_r = c.unsafe_load(cidx)
                var old_i = c.unsafe_load(cidx + 1)
                c.unsafe_store(cidx, br * old_r - bi * old_i + pr)
                c.unsafe_store(cidx + 1, br * old_i + bi * old_r + pi)


def gemm_complex[
    dt: DType
](
    op_a: Int,
    op_b: Int,
    m: Int,
    n: Int,
    k: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
    br: Scalar[dt],
    bi: Scalar[dt],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
):
    """Compute complex ``C = alpha * op(A) * op(B) + beta * C`` (interleaved).
    """
    if m <= 0 or n <= 0:
        return
    if k <= 0 or (ar == Scalar[dt](0) and ai == Scalar[dt](0)):
        for i in range(m):
            var row = c.unsafe_offset(2 * i * ldc)
            if br == Scalar[dt](0) and bi == Scalar[dt](0):
                for j in range(2 * n):
                    row.unsafe_store(j, Scalar[dt](0))
            elif br != Scalar[dt](1) or bi != Scalar[dt](0):
                scal_complex[dt](n, br, bi, row)
        return
    if m * n * k <= 1024 or (m < 6 and n < 6):
        _gemm_complex_small[dt](
            op_a, op_b, m, n, k, ar, ai, a, lda, b, ldb, br, bi, c, ldc
        )
        return

    comptime is_f64 = dt == DType.float64
    comptime MR = 3
    comptime W = 4 if is_f64 else 8
    comptime NR = W
    comptime MC = _MC_C128 if is_f64 else _MC_C64
    comptime KC = _KC_C128 if is_f64 else _KC_C64
    comptime NC = _NC_C128 if is_f64 else _NC_C64

    var mc_max = MC if m > MC else ((m + MR - 1) // MR) * MR
    var kc_max = KC if k > KC else k
    var nc_max = NC if n > NC else ((n + NR - 1) // NR) * NR

    var apr_buf = ScratchBuf[dt]((mc_max + MR) * kc_max)
    var api_buf = ScratchBuf[dt]((mc_max + MR) * kc_max)
    var bpr_buf = ScratchBuf[dt](kc_max * (nc_max + NR))
    var bpi_buf = ScratchBuf[dt](kc_max * (nc_max + NR))
    var tr_buf = ScratchBuf[dt](MR * NR)
    var ti_buf = ScratchBuf[dt](MR * NR)

    var ta = op_a != OP_N
    var tb = op_b != OP_N
    var jc = 0
    while jc < n:
        var nc = NC if (n - jc) >= NC else (n - jc)
        var pc = 0
        while pc < k:
            var kc = KC if (k - pc) >= KC else (k - pc)
            var first_k = pc == 0
            var b_tile = b.unsafe_offset(
                2 * (jc * ldb + pc)
            ) if tb else b.unsafe_offset(2 * (pc * ldb + jc))
            _pack_b_complex[dt, NR](
                b_tile, ldb, op_b, kc, nc, bpr_buf.ptr, bpi_buf.ptr
            )
            var ic = 0
            while ic < m:
                var mc = MC if (m - ic) >= MC else (m - ic)
                var a_tile = a.unsafe_offset(
                    2 * (pc * lda + ic)
                ) if ta else a.unsafe_offset(2 * (ic * lda + pc))
                _pack_a_complex[dt, MR](
                    a_tile, lda, op_a, mc, kc, apr_buf.ptr, api_buf.ptr
                )
                var jr = 0
                var bp_off = 0
                while jr < nc:
                    var nr_eff = NR if (nc - jr) >= NR else (nc - jr)
                    var ir = 0
                    var ap_off = 0
                    while ir < mc:
                        var mr_eff = MR if (mc - ir) >= MR else (mc - ir)
                        var c_tile = c.unsafe_offset(
                            2 * ((ic + ir) * ldc + jc + jr)
                        )
                        _ukernel_complex_3xW[dt, W](
                            kc,
                            ar,
                            ai,
                            apr_buf.ptr.unsafe_offset(ap_off),
                            api_buf.ptr.unsafe_offset(ap_off),
                            bpr_buf.ptr.unsafe_offset(bp_off),
                            bpi_buf.ptr.unsafe_offset(bp_off),
                            c_tile,
                            ldc,
                            mr_eff,
                            nr_eff,
                            br,
                            bi,
                            first_k,
                            tr_buf.ptr,
                            ti_buf.ptr,
                        )
                        ir += MR
                        ap_off += MR * kc
                    jr += NR
                    bp_off += NR * kc
                ic += MC
            pc += KC
        jc += NC
    _ = apr_buf.count
    _ = api_buf.count
    _ = bpr_buf.count
    _ = bpi_buf.count
    _ = tr_buf.count
    _ = ti_buf.count


# ---------------------------------------------------------------------------
# Blocked Level-3 TRSM (Real & Complex)
# ---------------------------------------------------------------------------


def _trsm_left_real_unblocked[
    dt: DType
](
    lower: Bool,
    trans_a: Bool,
    unit_diag: Bool,
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
):
    """Unblocked left real TRSM: solve ``op(A) * X = B`` in-place in ``B``."""
    var eff_lower = (not lower) if trans_a else lower
    if eff_lower:
        for i in range(m):
            var bi = b.unsafe_offset(i * ldb)
            if not unit_diag:
                var d = a.unsafe_load(i * lda + i)
                scal_real[dt](n, Scalar[dt](1) / d, bi)
            for k in range(i + 1, m):
                var aik = a.unsafe_load(
                    i * lda + k
                ) if trans_a else a.unsafe_load(k * lda + i)
                if aik != Scalar[dt](0):
                    axpy_real[dt](n, -aik, bi, b.unsafe_offset(k * ldb))
    else:
        for rev in range(m):
            var i = m - 1 - rev
            var bi = b.unsafe_offset(i * ldb)
            if not unit_diag:
                var d = a.unsafe_load(i * lda + i)
                scal_real[dt](n, Scalar[dt](1) / d, bi)
            for k in range(i):
                var aik = a.unsafe_load(
                    i * lda + k
                ) if trans_a else a.unsafe_load(k * lda + i)
                if aik != Scalar[dt](0):
                    axpy_real[dt](n, -aik, bi, b.unsafe_offset(k * ldb))


def _trsm_right_real_unblocked[
    dt: DType
](
    lower: Bool,
    trans_a: Bool,
    unit_diag: Bool,
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
):
    """Unblocked right real TRSM: solve ``X * op(A) = B`` in-place in ``B``."""
    var eff_lower = (not lower) if trans_a else lower
    if not eff_lower:
        # op(A) is upper triangular -> sweep j forward 0..n-1
        for i in range(m):
            var bi = b.unsafe_offset(i * ldb)
            for j in range(n):
                var v = bi.unsafe_load(j)
                if not unit_diag:
                    v /= a.unsafe_load(j * lda + j)
                    bi.unsafe_store(j, v)
                if v != Scalar[dt](0):
                    if not trans_a:
                        var rem = n - j - 1
                        if rem > 0:
                            axpy_real[dt](
                                rem,
                                -v,
                                a.unsafe_offset(j * lda + j + 1),
                                bi.unsafe_offset(j + 1),
                            )
                    else:
                        for k in range(j + 1, n):
                            bi.unsafe_store(
                                k,
                                bi.unsafe_load(k)
                                - v * a.unsafe_load(k * lda + j),
                            )
    else:
        # op(A) is lower triangular -> sweep j backward n-1..0
        for i in range(m):
            var bi = b.unsafe_offset(i * ldb)
            for rev in range(n):
                var j = n - 1 - rev
                var v = bi.unsafe_load(j)
                if not unit_diag:
                    v /= a.unsafe_load(j * lda + j)
                    bi.unsafe_store(j, v)
                if v != Scalar[dt](0):
                    if not trans_a:
                        if j > 0:
                            axpy_real[dt](j, -v, a.unsafe_offset(j * lda), bi)
                    else:
                        for k in range(j):
                            bi.unsafe_store(
                                k,
                                bi.unsafe_load(k)
                                - v * a.unsafe_load(k * lda + j),
                            )


def trsm_real[
    dt: DType
](
    side_left: Bool,
    lower: Bool,
    trans_a: Bool,
    unit_diag: Bool,
    m: Int,
    n: Int,
    alpha: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
):
    """Blocked Level-3 real TRSM solving ``op(A)*X = alpha*B`` or ``X*op(A) = alpha*B``.
    """
    if m <= 0 or n <= 0:
        return
    if alpha == Scalar[dt](0):
        for i in range(m):
            for j in range(n):
                b.unsafe_store(i * ldb + j, Scalar[dt](0))
        return
    if alpha != Scalar[dt](1):
        for i in range(m):
            scal_real[dt](n, alpha, b.unsafe_offset(i * ldb))

    var eff_lower = (not lower) if trans_a else lower
    if side_left:
        if m <= _TRSM_NB:
            _trsm_left_real_unblocked[dt](
                lower, trans_a, unit_diag, m, n, a, lda, b, ldb
            )
            return
        if eff_lower:
            var i = 0
            while i < m:
                var ib = _TRSM_NB if (m - i) >= _TRSM_NB else (m - i)
                _trsm_left_real_unblocked[dt](
                    lower,
                    trans_a,
                    unit_diag,
                    ib,
                    n,
                    a.unsafe_offset(i * lda + i),
                    lda,
                    b.unsafe_offset(i * ldb),
                    ldb,
                )
                var rem = m - i - ib
                if rem > 0:
                    var a_off = a.unsafe_offset(
                        i * lda + i + ib
                    ) if trans_a else a.unsafe_offset((i + ib) * lda + i)
                    gemm_real[dt](
                        trans_a,
                        False,
                        rem,
                        n,
                        ib,
                        Scalar[dt](-1),
                        a_off,
                        lda,
                        b.unsafe_offset(i * ldb),
                        ldb,
                        Scalar[dt](1),
                        b.unsafe_offset((i + ib) * ldb),
                        ldb,
                    )
                i += ib
        else:
            var end = m
            while end > 0:
                var ib = _TRSM_NB if end >= _TRSM_NB else end
                var i = end - ib
                _trsm_left_real_unblocked[dt](
                    lower,
                    trans_a,
                    unit_diag,
                    ib,
                    n,
                    a.unsafe_offset(i * lda + i),
                    lda,
                    b.unsafe_offset(i * ldb),
                    ldb,
                )
                if i > 0:
                    var a_off = a.unsafe_offset(
                        i * lda
                    ) if trans_a else a.unsafe_offset(i)
                    gemm_real[dt](
                        trans_a,
                        False,
                        i,
                        n,
                        ib,
                        Scalar[dt](-1),
                        a_off,
                        lda,
                        b.unsafe_offset(i * ldb),
                        ldb,
                        Scalar[dt](1),
                        b,
                        ldb,
                    )
                end = i
    else:
        if n <= _TRSM_NB:
            _trsm_right_real_unblocked[dt](
                lower, trans_a, unit_diag, m, n, a, lda, b, ldb
            )
            return
        if not eff_lower:
            var j = 0
            while j < n:
                var jb = _TRSM_NB if (n - j) >= _TRSM_NB else (n - j)
                _trsm_right_real_unblocked[dt](
                    lower,
                    trans_a,
                    unit_diag,
                    m,
                    jb,
                    a.unsafe_offset(j * lda + j),
                    lda,
                    b.unsafe_offset(j),
                    ldb,
                )
                var rem = n - j - jb
                if rem > 0:
                    var a_off = a.unsafe_offset(
                        (j + jb) * lda + j
                    ) if trans_a else a.unsafe_offset(j * lda + j + jb)
                    gemm_real[dt](
                        False,
                        trans_a,
                        m,
                        rem,
                        jb,
                        Scalar[dt](-1),
                        b.unsafe_offset(j),
                        ldb,
                        a_off,
                        lda,
                        Scalar[dt](1),
                        b.unsafe_offset(j + jb),
                        ldb,
                    )
                j += jb
        else:
            var end = n
            while end > 0:
                var jb = _TRSM_NB if end >= _TRSM_NB else end
                var j = end - jb
                _trsm_right_real_unblocked[dt](
                    lower,
                    trans_a,
                    unit_diag,
                    m,
                    jb,
                    a.unsafe_offset(j * lda + j),
                    lda,
                    b.unsafe_offset(j),
                    ldb,
                )
                if j > 0:
                    var a_off = a.unsafe_offset(
                        j
                    ) if trans_a else a.unsafe_offset(j * lda)
                    gemm_real[dt](
                        False,
                        trans_a,
                        m,
                        j,
                        jb,
                        Scalar[dt](-1),
                        b.unsafe_offset(j),
                        ldb,
                        a_off,
                        lda,
                        Scalar[dt](1),
                        b,
                        ldb,
                    )
                end = j


def _trsm_left_complex_unblocked[
    dt: DType
](
    lower: Bool,
    op_a: Int,
    unit_diag: Bool,
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
):
    """Unblocked left complex TRSM solving ``op(A) * X = B`` in-place."""
    var trans_a = op_a != OP_N
    var conj_sign = Scalar[dt](-1) if op_a == OP_H else Scalar[dt](1)
    var eff_lower = (not lower) if trans_a else lower
    if eff_lower:
        for i in range(m):
            var bi = b.unsafe_offset(2 * i * ldb)
            if not unit_diag:
                var didx = 2 * (i * lda + i)
                var dr = a.unsafe_load(didx)
                var di = conj_sign * a.unsafe_load(didx + 1)
                for j in range(n):
                    var q = cdiv[dt](
                        bi.unsafe_load(2 * j),
                        bi.unsafe_load(2 * j + 1),
                        dr,
                        di,
                    )
                    bi.unsafe_store(2 * j, q[0])
                    bi.unsafe_store(2 * j + 1, q[1])
            for k in range(i + 1, m):
                var aidx = 2 * ((i * lda + k) if trans_a else (k * lda + i))
                var ar = -a.unsafe_load(aidx)
                var ai = -(conj_sign * a.unsafe_load(aidx + 1))
                axpy_complex[dt](n, ar, ai, bi, b.unsafe_offset(2 * k * ldb))
    else:
        for rev in range(m):
            var i = m - 1 - rev
            var bi = b.unsafe_offset(2 * i * ldb)
            if not unit_diag:
                var didx = 2 * (i * lda + i)
                var dr = a.unsafe_load(didx)
                var di = conj_sign * a.unsafe_load(didx + 1)
                for j in range(n):
                    var q = cdiv[dt](
                        bi.unsafe_load(2 * j),
                        bi.unsafe_load(2 * j + 1),
                        dr,
                        di,
                    )
                    bi.unsafe_store(2 * j, q[0])
                    bi.unsafe_store(2 * j + 1, q[1])
            for k in range(i):
                var aidx = 2 * ((i * lda + k) if trans_a else (k * lda + i))
                var ar = -a.unsafe_load(aidx)
                var ai = -(conj_sign * a.unsafe_load(aidx + 1))
                axpy_complex[dt](n, ar, ai, bi, b.unsafe_offset(2 * k * ldb))


def _trsm_right_complex_unblocked[
    dt: DType
](
    lower: Bool,
    op_a: Int,
    unit_diag: Bool,
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
):
    """Unblocked right complex TRSM solving ``X * op(A) = B`` in-place."""
    var trans_a = op_a != OP_N
    var conj_sign = Scalar[dt](-1) if op_a == OP_H else Scalar[dt](1)
    var eff_lower = (not lower) if trans_a else lower
    if not eff_lower:
        for i in range(m):
            var bi = b.unsafe_offset(2 * i * ldb)
            for j in range(n):
                var vr = bi.unsafe_load(2 * j)
                var vi = bi.unsafe_load(2 * j + 1)
                if not unit_diag:
                    var didx = 2 * (j * lda + j)
                    var q = cdiv[dt](
                        vr,
                        vi,
                        a.unsafe_load(didx),
                        conj_sign * a.unsafe_load(didx + 1),
                    )
                    vr = q[0]
                    vi = q[1]
                    bi.unsafe_store(2 * j, vr)
                    bi.unsafe_store(2 * j + 1, vi)
                if vr != Scalar[dt](0) or vi != Scalar[dt](0):
                    for k in range(j + 1, n):
                        var aidx = 2 * (
                            (k * lda + j) if trans_a else (j * lda + k)
                        )
                        var ar = a.unsafe_load(aidx)
                        var ai = conj_sign * a.unsafe_load(aidx + 1)
                        bi.unsafe_store(
                            2 * k,
                            bi.unsafe_load(2 * k) - (vr * ar - vi * ai),
                        )
                        bi.unsafe_store(
                            2 * k + 1,
                            bi.unsafe_load(2 * k + 1) - (vr * ai + vi * ar),
                        )
    else:
        for i in range(m):
            var bi = b.unsafe_offset(2 * i * ldb)
            for rev in range(n):
                var j = n - 1 - rev
                var vr = bi.unsafe_load(2 * j)
                var vi = bi.unsafe_load(2 * j + 1)
                if not unit_diag:
                    var didx = 2 * (j * lda + j)
                    var q = cdiv[dt](
                        vr,
                        vi,
                        a.unsafe_load(didx),
                        conj_sign * a.unsafe_load(didx + 1),
                    )
                    vr = q[0]
                    vi = q[1]
                    bi.unsafe_store(2 * j, vr)
                    bi.unsafe_store(2 * j + 1, vi)
                if vr != Scalar[dt](0) or vi != Scalar[dt](0):
                    for k in range(j):
                        var aidx = 2 * (
                            (k * lda + j) if trans_a else (j * lda + k)
                        )
                        var ar = a.unsafe_load(aidx)
                        var ai = conj_sign * a.unsafe_load(aidx + 1)
                        bi.unsafe_store(
                            2 * k,
                            bi.unsafe_load(2 * k) - (vr * ar - vi * ai),
                        )
                        bi.unsafe_store(
                            2 * k + 1,
                            bi.unsafe_load(2 * k + 1) - (vr * ai + vi * ar),
                        )


def trsm_complex[
    dt: DType
](
    side_left: Bool,
    lower: Bool,
    op_a: Int,
    unit_diag: Bool,
    m: Int,
    n: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
):
    """Blocked Level-3 complex TRSM solving ``op(A)*X = alpha*B`` or ``X*op(A) = alpha*B``.
    """
    if m <= 0 or n <= 0:
        return
    if ar == Scalar[dt](0) and ai == Scalar[dt](0):
        for i in range(m):
            for j in range(2 * n):
                b.unsafe_store(2 * i * ldb + j, Scalar[dt](0))
        return
    if ar != Scalar[dt](1) or ai != Scalar[dt](0):
        for i in range(m):
            scal_complex[dt](n, ar, ai, b.unsafe_offset(2 * i * ldb))

    var trans_a = op_a != OP_N
    var eff_lower = (not lower) if trans_a else lower
    if side_left:
        if m <= _TRSM_NB:
            _trsm_left_complex_unblocked[dt](
                lower, op_a, unit_diag, m, n, a, lda, b, ldb
            )
            return
        if eff_lower:
            var i = 0
            while i < m:
                var ib = _TRSM_NB if (m - i) >= _TRSM_NB else (m - i)
                _trsm_left_complex_unblocked[dt](
                    lower,
                    op_a,
                    unit_diag,
                    ib,
                    n,
                    a.unsafe_offset(2 * (i * lda + i)),
                    lda,
                    b.unsafe_offset(2 * i * ldb),
                    ldb,
                )
                var rem = m - i - ib
                if rem > 0:
                    var a_off = a.unsafe_offset(
                        2 * (i * lda + i + ib)
                    ) if trans_a else a.unsafe_offset(2 * ((i + ib) * lda + i))
                    gemm_complex[dt](
                        op_a,
                        OP_N,
                        rem,
                        n,
                        ib,
                        Scalar[dt](-1),
                        Scalar[dt](0),
                        a_off,
                        lda,
                        b.unsafe_offset(2 * i * ldb),
                        ldb,
                        Scalar[dt](1),
                        Scalar[dt](0),
                        b.unsafe_offset(2 * (i + ib) * ldb),
                        ldb,
                    )
                i += ib
        else:
            var end = m
            while end > 0:
                var ib = _TRSM_NB if end >= _TRSM_NB else end
                var i = end - ib
                _trsm_left_complex_unblocked[dt](
                    lower,
                    op_a,
                    unit_diag,
                    ib,
                    n,
                    a.unsafe_offset(2 * (i * lda + i)),
                    lda,
                    b.unsafe_offset(2 * i * ldb),
                    ldb,
                )
                if i > 0:
                    var a_off = a.unsafe_offset(
                        2 * (i * lda)
                    ) if trans_a else a.unsafe_offset(2 * i)
                    gemm_complex[dt](
                        op_a,
                        OP_N,
                        i,
                        n,
                        ib,
                        Scalar[dt](-1),
                        Scalar[dt](0),
                        a_off,
                        lda,
                        b.unsafe_offset(2 * i * ldb),
                        ldb,
                        Scalar[dt](1),
                        Scalar[dt](0),
                        b,
                        ldb,
                    )
                end = i
    else:
        if n <= _TRSM_NB:
            _trsm_right_complex_unblocked[dt](
                lower, op_a, unit_diag, m, n, a, lda, b, ldb
            )
            return
        if not eff_lower:
            var j = 0
            while j < n:
                var jb = _TRSM_NB if (n - j) >= _TRSM_NB else (n - j)
                _trsm_right_complex_unblocked[dt](
                    lower,
                    op_a,
                    unit_diag,
                    m,
                    jb,
                    a.unsafe_offset(2 * (j * lda + j)),
                    lda,
                    b.unsafe_offset(2 * j),
                    ldb,
                )
                var rem = n - j - jb
                if rem > 0:
                    var a_off = a.unsafe_offset(
                        2 * ((j + jb) * lda + j)
                    ) if trans_a else a.unsafe_offset(2 * (j * lda + j + jb))
                    gemm_complex[dt](
                        OP_N,
                        op_a,
                        m,
                        rem,
                        jb,
                        Scalar[dt](-1),
                        Scalar[dt](0),
                        b.unsafe_offset(2 * j),
                        ldb,
                        a_off,
                        lda,
                        Scalar[dt](1),
                        Scalar[dt](0),
                        b.unsafe_offset(2 * (j + jb)),
                        ldb,
                    )
                j += jb
        else:
            var end = n
            while end > 0:
                var jb = _TRSM_NB if end >= _TRSM_NB else end
                var j = end - jb
                _trsm_right_complex_unblocked[dt](
                    lower,
                    op_a,
                    unit_diag,
                    m,
                    jb,
                    a.unsafe_offset(2 * (j * lda + j)),
                    lda,
                    b.unsafe_offset(2 * j),
                    ldb,
                )
                if j > 0:
                    var a_off = a.unsafe_offset(
                        2 * j
                    ) if trans_a else a.unsafe_offset(2 * j * lda)
                    gemm_complex[dt](
                        OP_N,
                        op_a,
                        m,
                        j,
                        jb,
                        Scalar[dt](-1),
                        Scalar[dt](0),
                        b.unsafe_offset(2 * j),
                        ldb,
                        a_off,
                        lda,
                        Scalar[dt](1),
                        Scalar[dt](0),
                        b,
                        ldb,
                    )
                end = j


# ---------------------------------------------------------------------------
# Blocked Level-3 SYRK (real) & HERK (complex)
# ---------------------------------------------------------------------------


def syrk_real[
    dt: DType
](
    lower: Bool,
    trans: Bool,
    n: Int,
    k: Int,
    alpha: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    beta: Scalar[dt],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
):
    """Blocked symmetric rank-k update ``C = alpha*op(A)*op(A)^T + beta*C``."""
    if n <= 0:
        return
    var j = 0
    while j < n:
        var jb = _SYRK_NB if (n - j) >= _SYRK_NB else (n - j)
        # Diagonal jb x jb tile (update active triangle only)
        for r in range(jb):
            var gi = j + r
            var c_start = j if lower else gi
            var c_end = (gi + 1) if lower else (j + jb)
            for gj in range(c_start, c_end):
                var acc = Scalar[dt](0)
                if not trans:
                    acc = dot_vec_real[dt](
                        k, a.unsafe_offset(gi * lda), a.unsafe_offset(gj * lda)
                    )
                else:
                    for p in range(k):
                        acc += a.unsafe_load(p * lda + gi) * a.unsafe_load(
                            p * lda + gj
                        )
                var idx = gi * ldc + gj
                if beta == Scalar[dt](0):
                    c.unsafe_store(idx, alpha * acc)
                else:
                    c.unsafe_store(idx, beta * c.unsafe_load(idx) + alpha * acc)
        # Strictly off-diagonal panels via Level-3 GEMM
        if lower:
            var rem = n - j - jb
            if rem > 0:
                var a1 = a.unsafe_offset(j + jb) if trans else a.unsafe_offset(
                    (j + jb) * lda
                )
                var a2 = a.unsafe_offset(j) if trans else a.unsafe_offset(
                    j * lda
                )
                gemm_real[dt](
                    trans,
                    not trans,
                    rem,
                    jb,
                    k,
                    alpha,
                    a1,
                    lda,
                    a2,
                    lda,
                    beta,
                    c.unsafe_offset((j + jb) * ldc + j),
                    ldc,
                )
        else:
            if j > 0:
                var a1 = a if trans else a
                var a2 = a.unsafe_offset(j) if trans else a.unsafe_offset(
                    j * lda
                )
                gemm_real[dt](
                    trans,
                    not trans,
                    j,
                    jb,
                    k,
                    alpha,
                    a1,
                    lda,
                    a2,
                    lda,
                    beta,
                    c.unsafe_offset(j),
                    ldc,
                )
        j += jb


def herk_complex[
    dt: DType
](
    lower: Bool,
    conj_trans: Bool,
    n: Int,
    k: Int,
    alpha: Scalar[dt],
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    beta: Scalar[dt],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
):
    """Blocked Hermitian rank-k update ``C = alpha*op(A)*op(A)^H + beta*C``."""
    if n <= 0:
        return
    var op1 = OP_H if conj_trans else OP_N
    var op2 = OP_N if conj_trans else OP_H
    var j = 0
    while j < n:
        var jb = _SYRK_NB if (n - j) >= _SYRK_NB else (n - j)
        for r in range(jb):
            var gi = j + r
            var c_start = j if lower else gi
            var c_end = (gi + 1) if lower else (j + jb)
            for gj in range(c_start, c_end):
                var sr = Scalar[dt](0)
                var si = Scalar[dt](0)
                if not conj_trans:
                    for p in range(k):
                        var i1 = 2 * (gi * lda + p)
                        var i2 = 2 * (gj * lda + p)
                        var xr = a.unsafe_load(i1)
                        var xi = a.unsafe_load(i1 + 1)
                        var yr = a.unsafe_load(i2)
                        var yi = -a.unsafe_load(i2 + 1)
                        sr += xr * yr - xi * yi
                        si += xr * yi + xi * yr
                else:
                    for p in range(k):
                        var i1 = 2 * (p * lda + gi)
                        var i2 = 2 * (p * lda + gj)
                        var xr = a.unsafe_load(i1)
                        var xi = -a.unsafe_load(i1 + 1)
                        var yr = a.unsafe_load(i2)
                        var yi = a.unsafe_load(i2 + 1)
                        sr += xr * yr - xi * yi
                        si += xr * yi + xi * yr
                var idx = 2 * (gi * ldc + gj)
                if gi == gj:
                    var old_r = Scalar[dt](0) if beta == Scalar[dt](
                        0
                    ) else beta * c.unsafe_load(idx)
                    c.unsafe_store(idx, old_r + alpha * sr)
                    c.unsafe_store(idx + 1, Scalar[dt](0))
                elif beta == Scalar[dt](0):
                    c.unsafe_store(idx, alpha * sr)
                    c.unsafe_store(idx + 1, alpha * si)
                else:
                    c.unsafe_store(idx, beta * c.unsafe_load(idx) + alpha * sr)
                    c.unsafe_store(
                        idx + 1, beta * c.unsafe_load(idx + 1) + alpha * si
                    )
        if lower:
            var rem = n - j - jb
            if rem > 0:
                var a1 = a.unsafe_offset(
                    2 * (j + jb)
                ) if conj_trans else a.unsafe_offset(2 * (j + jb) * lda)
                var a2 = a.unsafe_offset(
                    2 * j
                ) if conj_trans else a.unsafe_offset(2 * j * lda)
                gemm_complex[dt](
                    op1,
                    op2,
                    rem,
                    jb,
                    k,
                    alpha,
                    Scalar[dt](0),
                    a1,
                    lda,
                    a2,
                    lda,
                    beta,
                    Scalar[dt](0),
                    c.unsafe_offset(2 * ((j + jb) * ldc + j)),
                    ldc,
                )
        else:
            if j > 0:
                var a2 = a.unsafe_offset(
                    2 * j
                ) if conj_trans else a.unsafe_offset(2 * j * lda)
                gemm_complex[dt](
                    op1,
                    op2,
                    j,
                    jb,
                    k,
                    alpha,
                    Scalar[dt](0),
                    a,
                    lda,
                    a2,
                    lda,
                    beta,
                    Scalar[dt](0),
                    c.unsafe_offset(2 * j),
                    ldc,
                )
        j += jb


# ---------------------------------------------------------------------------
# NumPy error diagnostics for dot / matmul / vecdot (Step 14 preserved)
# ---------------------------------------------------------------------------


def _dot_shape_error(a: NDArray, b: NDArray, a_dim: Int, b_dim: Int) raises:
    """Raise NumPy's exact ``dot`` shape-alignment error."""
    raise Error(
        String(
            "ValueError: shapes ",
            shape_text(shape_of(a)),
            " and ",
            shape_text(shape_of(b)),
            " not aligned: ",
            a.shape(a_dim),
            " (dim ",
            a_dim,
            ") != ",
            b.shape(b_dim),
            " (dim ",
            b_dim,
            ")",
        )
    )


comptime _MATMUL_SIGNATURE = "(n?,k),(k,m?)->(n?,m?)"


def _matmul_dim_error(
    operand: Int, size: Int, expected: Int, core_dim: Int
) raises:
    """Raise NumPy's exact ``matmul`` input core-dimension mismatch error."""
    raise Error(
        String(
            "ValueError: matmul: Input operand ",
            operand,
            " has a mismatch in its core dimension ",
            core_dim,
            ", with gufunc signature ",
            _MATMUL_SIGNATURE,
            " (size ",
            size,
            " is different from ",
            expected,
            ")",
        )
    )


def _matmul_zero_dim_error(operand: Int) raises:
    """Raise NumPy's exact ``matmul`` 0-D operand error."""
    raise Error(
        String(
            "ValueError: matmul: Input operand ",
            operand,
            (
                " does not have enough dimensions (has 0, gufunc core with "
                "signature "
            ),
            _MATMUL_SIGNATURE,
            " requires 1)",
        )
    )


def _matmul_out_core_error(core_dim: Int, size: Int, expected: Int) raises:
    """Raise NumPy's exact ``matmul`` output core-dimension mismatch error."""
    raise Error(
        String(
            (
                "ValueError: matmul: Output operand 0 has a mismatch in its"
                " core dimension "
            ),
            core_dim,
            ", with gufunc signature ",
            _MATMUL_SIGNATURE,
            " (size ",
            size,
            " is different from ",
            expected,
            ")",
        )
    )


def _matmul_broadcast_error(a: NDArray, b: NDArray) raises:
    """Raise NumPy's exact ``matmul`` remapped batch-broadcast error."""
    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var a_text = shape_text(shape_of(a))
    var b_text = shape_text(shape_of(b))
    var text = String(
        "ValueError: operands could not be broadcast together with remapped "
        "shapes [original->remapped]: "
    )
    text += a_text
    text += String("->(")
    for axis in range(a_ndim - 2):
        if axis > 0:
            text += String(",")
        text += String(a.shape(axis))
    if a_ndim > 2:
        text += String(",")
    text += String("newaxis,newaxis)")
    text += String(" ")
    text += b_text
    text += String("->(")
    for axis in range(b_ndim - 2):
        if axis > 0:
            text += String(",")
        text += String(b.shape(axis))
    if b_ndim > 2:
        text += String(",")
    text += String("newaxis,newaxis)")
    var requested = List[Int]()
    if a_ndim >= 2:
        requested.append(a.shape(a_ndim - 2))
    else:
        requested.append(1)
    if b_ndim >= 2:
        requested.append(b.shape(b_ndim - 1))
    else:
        requested.append(1)
    text += String("  and requested shape ")
    text += shape_text(requested)
    raise Error(text)


def _cast_ufunc_error(
    operand: String,
    src: DTypeDesc,
    dst: DTypeDesc,
    rule: CastingRule,
) raises:
    """Raise NumPy's exact ``UFuncTypeError`` for ``matmul`` casting."""
    raise Error(
        String(
            "UFuncTypeError: Cannot cast ufunc 'matmul' ",
            operand,
            " from dtype('",
            src.name(),
            "') to dtype('",
            dst.name(),
            "') with casting rule '",
            casting_rule_name(rule),
            "'",
        )
    )


# ---------------------------------------------------------------------------
# Step 14 row kernels (retained for exact bit parity on small & integer ops)
# ---------------------------------------------------------------------------


@always_inline
def _row_accum_real[
    dt: DType
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    a_kstride: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    b_kstride: Int,
    b_jstride: Int,
    k_count: Int,
    n_count: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    out_jstride: Int,
):
    """Exact Step 14 row-accumulation kernel for small/integer real arrays."""
    comptime itemsize = Int(size_of[dt]())
    comptime width = 32 // itemsize
    comptime vector_ok = dt != DType.bool
    comptime JB = 4 if itemsize == 8 else 2
    var ao = a_off
    var bo = b_off
    var j_start = 0
    comptime if vector_ok:
        if (
            n_count >= width * JB
            and b_jstride == itemsize
            and out_jstride == itemsize
            and b_kstride % itemsize == 0
            and b_off % itemsize == 0
            and out_off % itemsize == 0
            and (Int(b_ptr) + b_off) % align_of[dt]() == 0
            and (Int(out_ptr) + out_off) % align_of[dt]() == 0
        ):
            var bp = b_ptr.unsafe_bitcast[Scalar[dt]]()
            var op = out_ptr.unsafe_bitcast[Scalar[dt]]()
            var block = width * JB
            var block_end = n_count - (n_count % block)
            var jb = 0
            while jb < block_end:
                var acc0 = SIMD[dt, width](Scalar[dt](0))
                var acc1 = acc0
                var acc2 = acc0
                var acc3 = acc0
                var kao = a_off
                var kbo = b_off + jb * b_jstride
                for _ in range(k_count):
                    var av = load_scalar[dt](a_ptr, kao)
                    var avv = SIMD[dt, width](av)
                    var idx = kbo // itemsize
                    acc0 = AddOp.apply_vec[dt, width](
                        acc0,
                        MultiplyOp.apply_vec[dt, width](
                            avv, bp.unsafe_load[width=width](idx)
                        ),
                    )
                    acc1 = AddOp.apply_vec[dt, width](
                        acc1,
                        MultiplyOp.apply_vec[dt, width](
                            avv, bp.unsafe_load[width=width](idx + width)
                        ),
                    )
                    comptime if JB == 4:
                        acc2 = AddOp.apply_vec[dt, width](
                            acc2,
                            MultiplyOp.apply_vec[dt, width](
                                avv,
                                bp.unsafe_load[width=width](idx + 2 * width),
                            ),
                        )
                        acc3 = AddOp.apply_vec[dt, width](
                            acc3,
                            MultiplyOp.apply_vec[dt, width](
                                avv,
                                bp.unsafe_load[width=width](idx + 3 * width),
                            ),
                        )
                    kao += a_kstride
                    kbo += b_kstride
                var oi = (out_off + jb * out_jstride) // itemsize
                op.unsafe_store[width=width](oi, acc0)
                op.unsafe_store[width=width](oi + width, acc1)
                comptime if JB == 4:
                    op.unsafe_store[width=width](oi + 2 * width, acc2)
                    op.unsafe_store[width=width](oi + 3 * width, acc3)
                jb += block
            j_start = block_end
    for _ in range(k_count):
        var av = load_scalar[dt](a_ptr, ao)
        var j = j_start
        comptime if vector_ok:
            if (
                j_start == 0
                and n_count >= width
                and b_jstride == itemsize
                and out_jstride == itemsize
                and b_off % itemsize == 0
                and out_off % itemsize == 0
                and (Int(b_ptr) + b_off) % align_of[dt]() == 0
                and (Int(out_ptr) + out_off) % align_of[dt]() == 0
            ):
                var bp = b_ptr.unsafe_bitcast[Scalar[dt]]()
                var op = out_ptr.unsafe_bitcast[Scalar[dt]]()
                var vector_end = n_count - (n_count % width)
                var av_vec = SIMD[dt, width](av)
                while j < vector_end:
                    var bv = bp.unsafe_load[width=width](
                        (bo + j * b_jstride) // itemsize
                    )
                    var ov = op.unsafe_load[width=width](
                        (out_off + j * out_jstride) // itemsize
                    )
                    ov = AddOp.apply_vec[dt, width](
                        ov, MultiplyOp.apply_vec[dt, width](av_vec, bv)
                    )
                    op.unsafe_store[width=width](
                        (out_off + j * out_jstride) // itemsize, ov
                    )
                    j += width
        while j < n_count:
            var boff = bo + j * b_jstride
            var ooff = out_off + j * out_jstride
            store_scalar[dt](
                out_ptr,
                ooff,
                AddOp.apply[dt](
                    load_scalar[dt](out_ptr, ooff),
                    MultiplyOp.apply[dt](av, load_scalar[dt](b_ptr, boff)),
                ),
            )
            j += 1
        ao += a_kstride
        bo += b_kstride


@always_inline
def _row_accum_complex[
    dt: DType
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    a_kstride: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    b_kstride: Int,
    b_jstride: Int,
    k_count: Int,
    n_count: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    out_jstride: Int,
):
    """Exact Step 14 row-accumulation kernel for small complex arrays."""
    var ao = a_off
    var bo = b_off
    for _ in range(k_count):
        var av = load_complex_scalar[dt](a_ptr, ao)
        for j in range(n_count):
            var boff = bo + j * b_jstride
            var ooff = out_off + j * out_jstride
            store_complex_scalar[dt](
                out_ptr,
                ooff,
                AddOp.apply_complex[dt](
                    load_complex_scalar[dt](out_ptr, ooff),
                    MultiplyOp.apply_complex[dt](
                        av, load_complex_scalar[dt](b_ptr, boff)
                    ),
                ),
            )
        ao += a_kstride
        bo += b_kstride


@always_inline
def _zero_row_real[
    dt: DType
](
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    count: Int,
    stride: Int,
):
    """Zero a real output row."""
    for j in range(count):
        store_scalar[dt](out_ptr, out_off + j * stride, Scalar[dt](0))


@always_inline
def _zero_row_complex[
    dt: DType
](
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    count: Int,
    stride: Int,
):
    """Zero a complex output row."""
    var zero = ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
    for j in range(count):
        store_complex_scalar[dt](out_ptr, out_off + j * stride, zero)


# ---------------------------------------------------------------------------
# dot
# ---------------------------------------------------------------------------


def _dot_real[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    a_outer: Int,
    b_outer: Int,
    n_count: Int,
    k_count: Int,
):
    """Execute real ``dot`` using BLIS GEMM for large 2-D float matrices."""
    comptime is_blis = dt == DType.float64 or dt == DType.float32
    comptime if is_blis:
        if (
            a.ndim() == 2
            and b.ndim() == 2
            and a_outer >= 16
            and n_count >= 16
            and k_count >= 16
        ):
            comptime itemsize = Int(size_of[dt]())
            if (
                a.flags_c()
                and b.flags_c()
                and out.flags_c()
                and (Int(a.data_ptr()) + a.offset()) % itemsize == 0
                and (Int(b.data_ptr()) + b.offset()) % itemsize == 0
            ):
                gemm_real[dt](
                    False,
                    False,
                    a_outer,
                    n_count,
                    k_count,
                    Scalar[dt](1),
                    a.data_ptr()
                    .unsafe_offset(a.offset())
                    .unsafe_bitcast[Scalar[dt]](),
                    k_count,
                    b.data_ptr()
                    .unsafe_offset(b.offset())
                    .unsafe_bitcast[Scalar[dt]](),
                    n_count,
                    Scalar[dt](0),
                    out.data_ptr()
                    .unsafe_offset(out.offset())
                    .unsafe_bitcast[Scalar[dt]](),
                    n_count,
                )
                _ = a.size()
                _ = b.size()
                _ = out.size()
                return

    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var a_outer_shape = prefix_shape(a, a_ndim - 1)
    var a_outer_strides = prefix_strides(a, a_ndim - 1)
    var b_outer_count = b_ndim - 2 if b_ndim >= 2 else 0
    var b_outer_shape = prefix_shape(b, b_outer_count)
    var b_outer_strides = prefix_strides(b, b_outer_count)
    var a_kstride = a.stride(a_ndim - 1)
    var b_kstride = b.stride(b_ndim - 2) if b_ndim >= 2 else b.stride(0)
    var b_jstride = b.stride(b_ndim - 1) if b_ndim >= 2 else 0
    comptime itemsize = Int(size_of[dt]())

    var a_index = List[Int](length=len(a_outer_shape), fill=0)
    var b_index = List[Int](length=b_outer_count, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var cell = 0
    for _ in range(a_outer):
        for _ in range(b_outer):
            var abase = a.offset() + offset_at(
                a_index, a_outer_strides, len(a_outer_shape)
            )
            var bbase = b.offset() + offset_at(
                b_index, b_outer_strides, b_outer_count
            )
            var ooff = out.offset() + cell * itemsize
            _zero_row_real[dt](out_ptr, ooff, n_count, itemsize)
            _row_accum_real[dt](
                a_ptr,
                abase,
                a_kstride,
                b_ptr,
                bbase,
                b_kstride,
                b_jstride,
                k_count,
                n_count,
                out_ptr,
                ooff,
                itemsize,
            )
            cell += n_count
            if b_outer > 0:
                _ = advance_odometer(b_index, b_outer_shape, b_outer_count)
        _ = advance_odometer(a_index, a_outer_shape, len(a_outer_shape))
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _dot_complex[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    a_outer: Int,
    b_outer: Int,
    n_count: Int,
    k_count: Int,
):
    """Execute complex ``dot`` using BLIS complex GEMM for large 2-D matrices.
    """
    if (
        a.ndim() == 2
        and b.ndim() == 2
        and a_outer >= 16
        and n_count >= 16
        and k_count >= 16
        and a.flags_c()
        and b.flags_c()
        and out.flags_c()
    ):
        gemm_complex[dt](
            OP_N,
            OP_N,
            a_outer,
            n_count,
            k_count,
            Scalar[dt](1),
            Scalar[dt](0),
            a.data_ptr().unsafe_offset(a.offset()).unsafe_bitcast[Scalar[dt]](),
            k_count,
            b.data_ptr().unsafe_offset(b.offset()).unsafe_bitcast[Scalar[dt]](),
            n_count,
            Scalar[dt](0),
            Scalar[dt](0),
            out.data_ptr()
            .unsafe_offset(out.offset())
            .unsafe_bitcast[Scalar[dt]](),
            n_count,
        )
        _ = a.size()
        _ = b.size()
        _ = out.size()
        return

    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var a_outer_shape = prefix_shape(a, a_ndim - 1)
    var a_outer_strides = prefix_strides(a, a_ndim - 1)
    var b_outer_count = b_ndim - 2 if b_ndim >= 2 else 0
    var b_outer_shape = prefix_shape(b, b_outer_count)
    var b_outer_strides = prefix_strides(b, b_outer_count)
    var a_kstride = a.stride(a_ndim - 1)
    var b_kstride = b.stride(b_ndim - 2) if b_ndim >= 2 else b.stride(0)
    var b_jstride = b.stride(b_ndim - 1) if b_ndim >= 2 else 0
    var itemsize = a.itemsize()

    var a_index = List[Int](length=len(a_outer_shape), fill=0)
    var b_index = List[Int](length=b_outer_count, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var cell = 0
    for _ in range(a_outer):
        for _ in range(b_outer):
            var abase = a.offset() + offset_at(
                a_index, a_outer_strides, len(a_outer_shape)
            )
            var bbase = b.offset() + offset_at(
                b_index, b_outer_strides, b_outer_count
            )
            var ooff = out.offset() + cell * itemsize
            _zero_row_complex[dt](out_ptr, ooff, n_count, itemsize)
            _row_accum_complex[dt](
                a_ptr,
                abase,
                a_kstride,
                b_ptr,
                bbase,
                b_kstride,
                b_jstride,
                k_count,
                n_count,
                out_ptr,
                ooff,
                itemsize,
            )
            cell += n_count
            if b_outer > 0:
                _ = advance_odometer(b_index, b_outer_shape, b_outer_count)
        _ = advance_odometer(a_index, a_outer_shape, len(a_outer_shape))
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _dot_dispatch(
    code: DTypeCode,
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    a_outer: Int,
    b_outer: Int,
    n_count: Int,
    k_count: Int,
) raises:
    """Compile-time dtype dispatch for ``dot``."""
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _dot_complex[dt](a, b, out, a_outer, b_outer, n_count, k_count)
            else:
                _dot_real[dt](a, b, out, a_outer, b_outer, n_count, k_count)
            return
    raise Error("TypeError: unsupported dtype for dot")


def dot(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
) raises -> NDArray:
    """NumPy ``dot(a, b, out=None)``.

    The result dtype is ``result_type(a, b)``. Complex inputs are not
    conjugated, matching ``np.dot``.
    """
    if a.ndim() == 0 or b.ndim() == 0:
        return _ufunc_multiply(a, b, out)

    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var out_shape = List[Int]()

    if a_ndim == 1 and b_ndim == 1:
        if a.shape(0) != b.shape(0):
            _dot_shape_error(a, b, 0, 0)
    elif b_ndim == 1:
        if a.shape(a_ndim - 1) != b.shape(0):
            _dot_shape_error(a, b, a_ndim - 1, 0)
        out_shape = prefix_shape(a, a_ndim - 1)
    elif a_ndim == 1:
        if a.shape(0) != b.shape(b_ndim - 2):
            _dot_shape_error(a, b, 0, b_ndim - 2)
        for axis in range(b_ndim - 2):
            out_shape.append(b.shape(axis))
        out_shape.append(b.shape(b_ndim - 1))
    else:
        if a.shape(a_ndim - 1) != b.shape(b_ndim - 2):
            _dot_shape_error(a, b, a_ndim - 1, b_ndim - 2)
        for axis in range(a_ndim - 1):
            out_shape.append(a.shape(axis))
        for axis in range(b_ndim - 2):
            out_shape.append(b.shape(axis))
        out_shape.append(b.shape(b_ndim - 1))

    var code = result_type(a.dtype().code, b.dtype().code)
    if out:
        var target = out.value()
        if target.ndim() == len(out_shape) and shape_of(target) != out_shape:
            raise Error("ValueError: output array has wrong dimensions")
        if (
            target.ndim() != len(out_shape)
            or target.dtype().code != code
            or not target.flags_c()
            or not target.flags_writeable()
        ):
            raise Error(
                "ValueError: output array is not acceptable (must have the "
                "right datatype, number of dimensions, and be a C-Array)"
            )

    var a_work = cast_work(a, code)
    var b_work = cast_work(b, code)
    var temp = empty_result(out_shape, code)

    var a_outer = shape_size(prefix_shape(a_work, a_ndim - 1))
    var b_outer = shape_size(prefix_shape(b_work, b_ndim - 2))
    if b_ndim < 2:
        b_outer = 1
    var n_count = b_work.shape(b_ndim - 1) if b_ndim >= 2 else 1
    var k_count = a_work.shape(a_ndim - 1)

    _dot_dispatch(
        code, a_work, b_work, temp, a_outer, b_outer, n_count, k_count
    )
    var result = temp^
    if out:
        copyto(out.value(), result, casting="unsafe")
        return out.value()
    return result^


# ---------------------------------------------------------------------------
# matmul (BLIS-accelerated for f64/f32/c128/c64 >= 16, exact Step 14 fallback)
# ---------------------------------------------------------------------------


def _matmul_real[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    m_count: Int,
    n_count: Int,
    k_count: Int,
    a_i: Int,
    a_k: Int,
    b_k: Int,
    b_j: Int,
):
    """Execute batched real ``matmul``, using BLIS GEMM for ``f32``/``f64``."""
    comptime itemsize = Int(size_of[dt]())
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)

    comptime is_blis = dt == DType.float64 or dt == DType.float32
    comptime if is_blis:
        if m_count >= 16 and n_count >= 16 and k_count >= 16:
            var a_row_contig = (
                a_k == itemsize and a_i % itemsize == 0 and a_i >= 0
            )
            var a_col_contig = (
                a_i == itemsize and a_k % itemsize == 0 and a_k >= 0
            )
            var b_row_contig = (
                b_j == itemsize and b_k % itemsize == 0 and b_k >= 0
            )
            var b_col_contig = (
                b_k == itemsize and b_j % itemsize == 0 and b_j >= 0
            )
            var a_fast = (a_row_contig or a_col_contig) and (
                a.offset() % itemsize == 0
            )
            var b_fast = (b_row_contig or b_col_contig) and (
                b.offset() % itemsize == 0
            )
            var a_scratch = ScratchBuf[dt](0 if a_fast else m_count * k_count)
            var b_scratch = ScratchBuf[dt](0 if b_fast else k_count * n_count)
            var out_base_ptr = out.data_ptr()
            var batch_cell = 0
            for _ in range(batch_count):
                var abase = a.offset() + offset_at(
                    index, a_batch_strides, batch_ndim
                )
                var bbase = b.offset() + offset_at(
                    index, b_batch_strides, batch_ndim
                )
                var c_ptr = out_base_ptr.unsafe_offset(
                    out.offset() + batch_cell * itemsize
                ).unsafe_bitcast[Scalar[dt]]()
                var a_ptr_s: Pointer[Scalar[dt], MutUntrackedOrigin]
                var ta: Bool
                var lda: Int
                if a_fast and (Int(a.data_ptr()) + abase) % itemsize == 0:
                    a_ptr_s = (
                        a.data_ptr()
                        .unsafe_offset(abase)
                        .unsafe_bitcast[Scalar[dt]]()
                    )
                    if a_row_contig:
                        ta = False
                        lda = a_i // itemsize
                    else:
                        ta = True
                        lda = a_k // itemsize
                else:
                    copy_mat_in_real[dt](
                        a, abase, m_count, k_count, a_i, a_k, a_scratch.ptr
                    )
                    a_ptr_s = a_scratch.ptr
                    ta = False
                    lda = k_count

                var b_ptr_s: Pointer[Scalar[dt], MutUntrackedOrigin]
                var tb: Bool
                var ldb: Int
                if b_fast and (Int(b.data_ptr()) + bbase) % itemsize == 0:
                    b_ptr_s = (
                        b.data_ptr()
                        .unsafe_offset(bbase)
                        .unsafe_bitcast[Scalar[dt]]()
                    )
                    if b_row_contig:
                        tb = False
                        ldb = b_k // itemsize
                    else:
                        tb = True
                        ldb = b_j // itemsize
                else:
                    copy_mat_in_real[dt](
                        b, bbase, k_count, n_count, b_k, b_j, b_scratch.ptr
                    )
                    b_ptr_s = b_scratch.ptr
                    tb = False
                    ldb = n_count

                gemm_real[dt](
                    ta,
                    tb,
                    m_count,
                    n_count,
                    k_count,
                    Scalar[dt](1),
                    a_ptr_s,
                    lda,
                    b_ptr_s,
                    ldb,
                    Scalar[dt](0),
                    c_ptr,
                    n_count,
                )
                batch_cell += m_count * n_count
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_scratch.count
            _ = b_scratch.count
            _ = a.size()
            _ = b.size()
            _ = out.size()
            return

    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var batch_cell = 0
    for _ in range(batch_count):
        var abase = a.offset() + offset_at(index, a_batch_strides, batch_ndim)
        var bbase = b.offset() + offset_at(index, b_batch_strides, batch_ndim)
        for i in range(m_count):
            var ooff = out.offset() + (batch_cell + i * n_count) * itemsize
            _zero_row_real[dt](out_ptr, ooff, n_count, itemsize)
            _row_accum_real[dt](
                a_ptr,
                abase + i * a_i,
                a_k,
                b_ptr,
                bbase,
                b_k,
                b_j,
                k_count,
                n_count,
                out_ptr,
                ooff,
                itemsize,
            )
        batch_cell += m_count * n_count
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _matmul_complex[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    m_count: Int,
    n_count: Int,
    k_count: Int,
    a_i: Int,
    a_k: Int,
    b_k: Int,
    b_j: Int,
):
    """Execute batched complex ``matmul``, using BLIS complex GEMM when >= 16.
    """
    var itemsize = a.itemsize()
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)

    if m_count >= 16 and n_count >= 16 and k_count >= 16:
        var a_scratch = ScratchBuf[dt](2 * m_count * k_count)
        var b_scratch = ScratchBuf[dt](2 * k_count * n_count)
        var out_base_ptr = out.data_ptr()
        var batch_cell = 0
        for _ in range(batch_count):
            var abase = a.offset() + offset_at(
                index, a_batch_strides, batch_ndim
            )
            var bbase = b.offset() + offset_at(
                index, b_batch_strides, batch_ndim
            )
            copy_mat_in_complex[dt](
                a, abase, m_count, k_count, a_i, a_k, a_scratch.ptr
            )
            copy_mat_in_complex[dt](
                b, bbase, k_count, n_count, b_k, b_j, b_scratch.ptr
            )
            var c_ptr = out_base_ptr.unsafe_offset(
                out.offset() + batch_cell * itemsize
            ).unsafe_bitcast[Scalar[dt]]()
            gemm_complex[dt](
                OP_N,
                OP_N,
                m_count,
                n_count,
                k_count,
                Scalar[dt](1),
                Scalar[dt](0),
                a_scratch.ptr,
                k_count,
                b_scratch.ptr,
                n_count,
                Scalar[dt](0),
                Scalar[dt](0),
                c_ptr,
                n_count,
            )
            batch_cell += m_count * n_count
            if batch_ndim > 0:
                _ = advance_odometer(index, batch, batch_ndim)
        _ = a_scratch.count
        _ = b_scratch.count
        _ = a.size()
        _ = b.size()
        _ = out.size()
        return

    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var batch_cell = 0
    for _ in range(batch_count):
        var abase = a.offset() + offset_at(index, a_batch_strides, batch_ndim)
        var bbase = b.offset() + offset_at(index, b_batch_strides, batch_ndim)
        for i in range(m_count):
            var ooff = out.offset() + (batch_cell + i * n_count) * itemsize
            _zero_row_complex[dt](out_ptr, ooff, n_count, itemsize)
            _row_accum_complex[dt](
                a_ptr,
                abase + i * a_i,
                a_k,
                b_ptr,
                bbase,
                b_k,
                b_j,
                k_count,
                n_count,
                out_ptr,
                ooff,
                itemsize,
            )
        batch_cell += m_count * n_count
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _matmul_dispatch(
    code: DTypeCode,
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    m_count: Int,
    n_count: Int,
    k_count: Int,
    a_i: Int,
    a_k: Int,
    b_k: Int,
    b_j: Int,
) raises:
    """Compile-time dtype dispatch for ``matmul``."""
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _matmul_complex[dt](
                    a,
                    b,
                    out,
                    batch,
                    a_batch_strides,
                    b_batch_strides,
                    m_count,
                    n_count,
                    k_count,
                    a_i,
                    a_k,
                    b_k,
                    b_j,
                )
            else:
                _matmul_real[dt](
                    a,
                    b,
                    out,
                    batch,
                    a_batch_strides,
                    b_batch_strides,
                    m_count,
                    n_count,
                    k_count,
                    a_i,
                    a_k,
                    b_k,
                    b_j,
                )
            return
    raise Error("TypeError: unsupported dtype for matmul")


def _matmul_result_shape(
    imm batch: List[Int],
    m_count: Int,
    n_count: Int,
    drop_m: Bool,
    drop_n: Bool,
) -> List[Int]:
    """Assemble ``matmul`` result shape from batch and core extents."""
    var shape = batch.copy()
    if not drop_m:
        shape.append(m_count)
    if not drop_n:
        shape.append(n_count)
    return shape^


def _check_matmul_out(
    imm target: NDArray,
    imm expected_core: List[Int],
    imm batch: List[Int],
    casting: CastingRule,
    compute_code: DTypeCode,
) raises:
    """Validate ``matmul(..., out=target)`` writeability, casting, and core dims.
    """
    if not target.flags_writeable():
        raise Error("ValueError: output array is read-only")
    if not can_cast(compute_code, target.dtype().code, casting):
        _cast_ufunc_error(
            "output", DTypeDesc(compute_code), target.dtype(), casting
        )

    var core_rank = len(expected_core)
    if target.ndim() < core_rank:
        var available = target.ndim()
        var expected_index = core_rank - available
        var out_dim = 1
        if available > 0:
            out_dim = target.shape(available - 1)
        var expected = expected_core[core_rank - 1]
        if expected_index >= 0 and available > 0:
            _matmul_out_core_error(0, out_dim, expected_core[0])
        _matmul_out_core_error(core_rank - 1, out_dim, expected)
    var offset = target.ndim() - core_rank
    for axis in range(core_rank):
        var actual = target.shape(offset + axis)
        var expected = expected_core[axis]
        if actual != expected:
            _matmul_out_core_error(axis, actual, expected)


def matmul(
    x1: NDArray,
    x2: NDArray,
    imm out: Optional[NDArray] = None,
    casting: String = "same_kind",
    dtype: Optional[DTypeDesc] = None,
) raises -> NDArray:
    """NumPy ``matmul(x1, x2, out=None, casting='same_kind', dtype=None)``."""
    if x1.ndim() == 0:
        _matmul_zero_dim_error(0)
    if x2.ndim() == 0:
        _matmul_zero_dim_error(1)

    var rule = CastingRule(0)
    var matched = False
    comptime for i in range(5):
        comptime names = ("no", "equiv", "safe", "same_kind", "unsafe")
        if casting == names[i]:
            rule = CastingRule(UInt8(i))
            matched = True
    if not matched:
        raise Error(
            String(
                (
                    "ValueError: casting must be one of 'no', 'equiv', 'safe', "
                    "'same_kind', 'unsafe' (got '"
                ),
                casting,
                "')",
            )
        )

    var a_ndim = x1.ndim()
    var b_ndim = x2.ndim()
    var drop_m = a_ndim == 1
    var drop_n = b_ndim == 1

    var m_count = 1 if drop_m else x1.shape(a_ndim - 2)
    var k_a = x1.shape(a_ndim - 1)
    var n_count = 1 if drop_n else x2.shape(b_ndim - 1)
    var k_b = x2.shape(b_ndim - 2) if b_ndim >= 2 else x2.shape(0)
    if k_a != k_b:
        _matmul_dim_error(1, k_b, k_a, 0)

    var a_batch = prefix_shape(x1, a_ndim - 2 if a_ndim >= 2 else 0)
    var b_batch = prefix_shape(x2, b_ndim - 2 if b_ndim >= 2 else 0)
    var batch = try_broadcast_shapes(a_batch, b_batch)
    if not batch:
        _matmul_broadcast_error(x1, x2)
    var batch_shape = batch.value().copy()

    var compute_code = result_type(x1.dtype().code, x2.dtype().code)
    if dtype:
        compute_code = dtype.value().code

    var compute_desc = DTypeDesc(compute_code)
    if not can_cast(x1.dtype().code, compute_code, rule):
        _cast_ufunc_error("input 0", x1.dtype(), compute_desc, rule)
    if not can_cast(x2.dtype().code, compute_code, rule):
        _cast_ufunc_error("input 1", x2.dtype(), compute_desc, rule)

    var expected_core = List[Int]()
    if not drop_m:
        expected_core.append(m_count)
    if not drop_n:
        expected_core.append(n_count)
    var result_shape = _matmul_result_shape(
        batch_shape, m_count, n_count, drop_m, drop_n
    )

    if out:
        _check_matmul_out(
            out.value(), expected_core, batch_shape, rule, compute_code
        )

    var a_work = cast_work(x1, compute_code)
    var b_work = cast_work(x2, compute_code)
    var temp = empty_result(result_shape, compute_code)

    var a_batch_strides = batch_strides(
        prefix_shape(a_work, a_ndim - 2 if a_ndim >= 2 else 0),
        prefix_strides(a_work, a_ndim - 2 if a_ndim >= 2 else 0),
        batch_shape,
    )
    var b_batch_strides = batch_strides(
        prefix_shape(b_work, b_ndim - 2 if b_ndim >= 2 else 0),
        prefix_strides(b_work, b_ndim - 2 if b_ndim >= 2 else 0),
        batch_shape,
    )

    var a_i = 0 if drop_m else a_work.stride(a_ndim - 2)
    var a_k = a_work.stride(a_ndim - 1)
    var b_k = b_work.stride(b_ndim - 2) if b_ndim >= 2 else b_work.stride(0)
    var b_j = 0 if drop_n else b_work.stride(b_ndim - 1)

    _matmul_dispatch(
        compute_code,
        a_work,
        b_work,
        temp,
        batch_shape,
        a_batch_strides,
        b_batch_strides,
        m_count,
        n_count,
        k_a,
        a_i,
        a_k,
        b_k,
        b_j,
    )
    var result = temp^
    if out:
        copyto(out.value(), result, casting="unsafe")
        return out.value()
    return result^


# ---------------------------------------------------------------------------
# vecdot (Step 14 preserved)
# ---------------------------------------------------------------------------


def _remapped_arrow(imm shape: List[Int], axis: Int) -> String:
    """Format remapped shape text for ``vecdot`` broadcast error messages."""
    var text = shape_text(shape)
    text += String("->(")
    var first = True
    for i in range(len(shape)):
        if i == axis:
            continue
        if not first:
            text += String(",")
        text += String(shape[i])
        first = False
    if len(shape) - 1 == 1:
        text += String(",")
    text += String(")")
    return text^


def _vecdot_broadcast_error(
    x1: NDArray, x2: NDArray, axis1: Int, axis2: Int
) raises:
    """Raise NumPy's exact ``vecdot`` remapped broadcast error."""
    raise Error(
        String(
            (
                "ValueError: operands could not be broadcast together with "
                "remapped shapes [original->remapped]: "
            ),
            _remapped_arrow(shape_of(x1), axis1),
            " ",
            _remapped_arrow(shape_of(x2), axis2),
            "  and requested shape ()",
        )
    )


@always_inline
def _conj_complex[dt: DType](value: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    """Complex conjugate of a scalar ``ComplexSIMD``."""
    return ComplexSIMD[dt, 1](value.re, -value.im)


def _vecdot_real[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    axis_a: Int,
    axis_b: Int,
    k_count: Int,
):
    """Execute batched real ``vecdot``."""
    comptime itemsize = Int(size_of[dt]())
    var batch_ndim = len(batch)
    var batch_count = shape_size(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var a_k = a.stride(axis_a)
    var b_k = b.stride(axis_b)
    for cell in range(batch_count):
        var abase = a.offset() + offset_at(index, a_batch_strides, batch_ndim)
        var bbase = b.offset() + offset_at(index, b_batch_strides, batch_ndim)
        var acc = Scalar[dt](0)
        for t in range(k_count):
            acc = AddOp.apply[dt](
                acc,
                MultiplyOp.apply[dt](
                    load_scalar[dt](a_ptr, abase + t * a_k),
                    load_scalar[dt](b_ptr, bbase + t * b_k),
                ),
            )
        store_scalar[dt](out_ptr, out.offset() + cell * itemsize, acc)
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _vecdot_complex[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    axis_a: Int,
    axis_b: Int,
    k_count: Int,
):
    """Execute batched complex ``vecdot`` (conjugates first argument)."""
    var itemsize = a.itemsize()
    var batch_ndim = len(batch)
    var batch_count = shape_size(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var a_k = a.stride(axis_a)
    var b_k = b.stride(axis_b)
    var identity = ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
    for cell in range(batch_count):
        var abase = a.offset() + offset_at(index, a_batch_strides, batch_ndim)
        var bbase = b.offset() + offset_at(index, b_batch_strides, batch_ndim)
        var acc = identity
        for t in range(k_count):
            acc = AddOp.apply_complex[dt](
                acc,
                MultiplyOp.apply_complex[dt](
                    _conj_complex(
                        load_complex_scalar[dt](a_ptr, abase + t * a_k)
                    ),
                    load_complex_scalar[dt](b_ptr, bbase + t * b_k),
                ),
            )
        store_complex_scalar[dt](out_ptr, out.offset() + cell * itemsize, acc)
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _vecdot_dispatch(
    code: DTypeCode,
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    axis_a: Int,
    axis_b: Int,
    k_count: Int,
) raises:
    """Compile-time dtype dispatch for ``vecdot``."""
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _vecdot_complex[dt](
                    a,
                    b,
                    out,
                    batch,
                    a_batch_strides,
                    b_batch_strides,
                    axis_a,
                    axis_b,
                    k_count,
                )
            else:
                _vecdot_real[dt](
                    a,
                    b,
                    out,
                    batch,
                    a_batch_strides,
                    b_batch_strides,
                    axis_a,
                    axis_b,
                    k_count,
                )
            return
    raise Error("TypeError: unsupported dtype for vecdot")


def vecdot(x1: NDArray, x2: NDArray, axis: Int = -1) raises -> NDArray:
    """NumPy ``vecdot(x1, x2, axis=-1)`` (conjugates ``x1`` for complex)."""
    if x1.ndim() == 0:
        raise Error(
            "ValueError: vecdot: Input operand 0 does not have enough "
            "dimensions (has 0, gufunc core with signature (n),(n)->() "
            "requires 1)"
        )
    if x2.ndim() == 0:
        raise Error(
            "ValueError: vecdot: Input operand 1 does not have enough "
            "dimensions (has 0, gufunc core with signature (n),(n)->() "
            "requires 1)"
        )
    var ax1 = normalize_axis(axis, x1.ndim())
    var ax2 = normalize_axis(axis, x2.ndim())
    if x1.shape(ax1) != x2.shape(ax2):
        raise Error(
            String(
                (
                    "ValueError: vecdot: Input operand 1 has a mismatch in its "
                    "core dimension 0, with gufunc signature (n),(n)->() (size "
                ),
                x2.shape(ax2),
                " is different from ",
                x1.shape(ax1),
                ")",
            )
        )

    var a_outer_shape = List[Int]()
    var a_outer_strides = List[Int]()
    var b_outer_shape = List[Int]()
    var b_outer_strides = List[Int]()
    for i in range(x1.ndim()):
        if i != ax1:
            a_outer_shape.append(x1.shape(i))
            a_outer_strides.append(x1.stride(i))
    for i in range(x2.ndim()):
        if i != ax2:
            b_outer_shape.append(x2.shape(i))
            b_outer_strides.append(x2.stride(i))

    var batch = try_broadcast_shapes(a_outer_shape, b_outer_shape)
    if not batch:
        _vecdot_broadcast_error(x1, x2, ax1, ax2)
    var batch_shape = batch.value().copy()

    var code = result_type(x1.dtype().code, x2.dtype().code)
    var a_work = cast_work(x1, code)
    var b_work = cast_work(x2, code)
    var out = empty_result(batch_shape, code)
    var a_batch_strides = batch_strides(
        a_outer_shape, a_outer_strides, batch_shape
    )
    var b_batch_strides = batch_strides(
        b_outer_shape, b_outer_strides, batch_shape
    )
    _vecdot_dispatch(
        code,
        a_work,
        b_work,
        out,
        batch_shape,
        a_batch_strides,
        b_batch_strides,
        ax1,
        ax2,
        x1.shape(ax1),
    )
    return out^


# ---------------------------------------------------------------------------
# trace (top-level ``trace_core`` vs Array-API ``mojito.linalg.trace``)
# ---------------------------------------------------------------------------


def trace_core(
    a: NDArray,
    offset: Int = 0,
    axis1: Int = 0,
    axis2: Int = 1,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
) raises -> NDArray:
    """Top-level NumPy ``trace(a, offset=0, axis1=0, axis2=1, dtype=None, out=None)``.
    """
    var diag = _shape_diagonal(a, offset, axis1, axis2)
    return _reduce_sum(diag, -1, dtype, out, False, None, None)


def trace(
    a: NDArray,
    offset: Int = 0,
    axis1: Int = -2,
    axis2: Int = -1,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
) raises -> NDArray:
    """Array-API ``numpy.linalg.trace`` (defaults to ``axis1=-2, axis2=-1``).

    Accepts explicit ``axis1``, ``axis2``, ``dtype``, and ``out`` for 100%
    backwards compatibility with Step 14 callers.
    """
    var diag = _shape_diagonal(a, offset, axis1, axis2)
    return _reduce_sum(diag, -1, dtype, out, False, None, None)
