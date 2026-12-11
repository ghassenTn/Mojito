"""AVX2/FMA Level-1 SIMD primitives and BLIS GEMM register micro-kernels.

Pure raw-pointer numerical kernels with zero ``NDArray`` dependencies:

* Level-1 SIMD primitives: ``axpy``, ``scal``, ``swap``, ``dot_vec``, ``nrm2``
  (real and complex);
* BLIS blocking constants tuned for Raptor Lake (48 KiB L1d, 1.25 MiB L2);
* ``gemm_real``: 4x12 (``float64``) and 6x16 (``float32``) FMA micro-kernels
  with L1/L2 packing;
* ``gemm_complex``: split real/imag planar-packed 3x4 (``complex128``) and
  3x8 (``complex64``) FMA micro-kernels.
"""

from std.math import abs, sqrt
from std.memory import Pointer
from std.sys import size_of

from mojito.linalg._common import OP_H, OP_N, ScratchBuf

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
