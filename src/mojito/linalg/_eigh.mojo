"""Symmetric and Hermitian eigensolvers (``eigh`` / ``eigvalsh``).

Implements blocked Householder tridiagonalization (``SYTRD``/``HETRD``),
implicit QL/QR (``STERF``/``STEQR``), Cuppen Divide-and-Conquer (``STEDC``
with Borges-Gragg rational secular solver + Gu-Eisenstat Lowener eigenvector
reconstruction + Level-3 ``GEMM`` merge), and blocked ``ORMTR``/``UNMTR``
back-transformation.
"""

from std.collections import List
from std.math import abs, sqrt
from std.memory import Pointer

from mojito.array import NDArray
from mojito.dtype import DTypeCode
from mojito.iteration import shape_size
from mojito.linalg._blas_level3 import (
    axpy_complex,
    axpy_real,
    dot_vec_real,
    dotc_vec_complex,
    gemm_complex,
    gemm_real,
    hemv_complex,
    symv_real,
)
from mojito.linalg._common import (
    EPS_F64,
    NAN_F64,
    OP_H,
    OP_N,
    SAFMIN_F64,
    EighResult,
    IntScratch,
    ScratchBuf,
    advance_odometer,
    assert_stacked_square,
    cast_work,
    common_type_1,
    copy_mat_in_complex,
    copy_mat_in_real,
    copy_mat_out_complex,
    copy_mat_out_real,
    dlapy2,
    empty_result,
    is_complex_code,
    is_finite_f64,
    is_nan_f64,
    libm_copysign,
    offset_at,
    prefix_shape,
    prefix_strides,
    raise_eig_nonconvergence,
    real_type_code,
    sort_asc_with_perm,
    value_error,
)
from mojito.linalg._qr import (
    larfg_complex,
    larfg_real,
    ormqr_left_real,
    unmqr_left_complex,
)

comptime _TRD_NB: Int = 32
comptime _STEDC_CUTOFF: Int = 64
comptime _SMLNUM: Float64 = SAFMIN_F64 / EPS_F64


# ---------------------------------------------------------------------------
# Givens rotation generator (LAPACK DLARTG)
# ---------------------------------------------------------------------------


@always_inline
def _dlartg(f: Float64, g: Float64) -> Tuple[Float64, Float64, Float64]:
    """Compute Givens rotation ``[c s; -s c] * [f; g] = [r; 0]`` (overflow-safe).
    """
    if g == 0.0:
        return (1.0, 0.0, f)
    if f == 0.0:
        return (0.0, 1.0 if g >= 0.0 else -1.0, abs(g))
    var r = dlapy2(f, g)
    if f < 0.0:
        r = -r
    return (f / r, g / r, r)


# ---------------------------------------------------------------------------
# Stage 1 (Symmetric / Hermitian): Blocked Householder Tridiagonalization
# ---------------------------------------------------------------------------


def _sytd2_lower(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    lda: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    tau: Pointer[Float64, MutUntrackedOrigin],
    work: Pointer[Float64, MutUntrackedOrigin],
):
    """Unblocked real lower Householder tridiagonalization ``A = Q * T * Q^T``.
    """
    if n <= 0:
        return
    for i in range(n - 1):
        var rem = n - i - 1
        var res = larfg_real[DType.float64](
            rem,
            a.unsafe_load((i + 1) * lda + i),
            a.unsafe_offset((i + 2) * lda + i) if rem > 1 else a,
            lda,
        )
        var beta = res[0]
        var t = res[1]
        e.unsafe_store(i, beta)
        tau.unsafe_store(i, t)
        if t != 0.0:
            a.unsafe_store((i + 1) * lda + i, 1.0)
            # Extract v into work[0..rem)
            for k in range(rem):
                work.unsafe_store(k, a.unsafe_load((i + 1 + k) * lda + i))
            var p = work.unsafe_offset(rem)
            symv_real[DType.float64](
                True,
                rem,
                t,
                a.unsafe_offset((i + 1) * lda + i + 1),
                lda,
                work,
                0.0,
                p,
            )
            var alpha = -0.5 * t * dot_vec_real[DType.float64](rem, p, work)
            axpy_real[DType.float64](rem, alpha, work, p)
            # Symmetric rank-2 update of lower triangle A[i+1:n, i+1:n]
            for r in range(rem):
                var vr = work.unsafe_load(r)
                var pr = p.unsafe_load(r)
                var row = a.unsafe_offset((i + 1 + r) * lda + i + 1)
                axpy_real[DType.float64](r + 1, -vr, p, row)
                axpy_real[DType.float64](r + 1, -pr, work, row)
        a.unsafe_store((i + 1) * lda + i, beta)
        d.unsafe_store(i, a.unsafe_load(i * lda + i))
    d.unsafe_store(n - 1, a.unsafe_load((n - 1) * lda + n - 1))


def _sytrd_blocked_lower(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    lda: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    tau: Pointer[Float64, MutUntrackedOrigin],
):
    """Blocked real lower Householder tridiagonalization (``LATRD`` + ``GEMM``).
    """
    if n <= 0:
        return
    var work = ScratchBuf[DType.float64](2 * n)
    if n <= _TRD_NB + 16:
        _sytd2_lower(n, a, lda, d, e, tau, work.ptr)
        _ = work.count
        return
    var nb = _TRD_NB
    var v_mat = ScratchBuf[DType.float64](n * nb)
    var w_mat = ScratchBuf[DType.float64](n * nb)
    var vp = v_mat.ptr
    var wp = w_mat.ptr

    var j = 0
    while j + nb < n - 16:
        var m = n - j
        # LATRD panel of width nb on A[j:n, j:n]
        for k in range(nb):
            var gk = j + k
            var rem = m - k - 1
            # Update column gk using prior k columns of V and W
            if k > 0:
                for r in range(k, m):
                    var s = a.unsafe_load((j + r) * lda + gk)
                    for c in range(k):
                        s -= vp.unsafe_load(r * nb + c) * wp.unsafe_load(
                            k * nb + c
                        ) + wp.unsafe_load(r * nb + c) * vp.unsafe_load(
                            k * nb + c
                        )
                    a.unsafe_store((j + r) * lda + gk, s)
            d.unsafe_store(gk, a.unsafe_load(gk * lda + gk))
            var res = larfg_real[DType.float64](
                rem,
                a.unsafe_load((gk + 1) * lda + gk),
                a.unsafe_offset((gk + 2) * lda + gk) if rem > 1 else a,
                lda,
            )
            var beta = res[0]
            var t = res[1]
            e.unsafe_store(gk, beta)
            tau.unsafe_store(gk, t)
            a.unsafe_store((gk + 1) * lda + gk, 1.0)
            # Copy reflector column into V[:, k] (zero for rows 0..k)
            for r in range(k + 1):
                vp.unsafe_store(r * nb + k, 0.0)
            for r in range(k + 1, m):
                var vr = a.unsafe_load((j + r) * lda + gk)
                vp.unsafe_store(r * nb + k, vr)
                work.ptr.unsafe_store(r - k - 1, vr)
            # Compute W[k+1:m, k] = t * A_rem * v
            var p = work.ptr.unsafe_offset(rem)
            if t != 0.0:
                symv_real[DType.float64](
                    True,
                    rem,
                    t,
                    a.unsafe_offset((gk + 1) * lda + gk + 1),
                    lda,
                    work.ptr,
                    0.0,
                    p,
                )
                # Correct for pending rank-2k updates from prior k columns:
                # p -= t * (V[k+1:, :k] * (W[k+1:, :k]^T * v) + W[k+1:, :k] * (V[k+1:, :k]^T * v))
                if k > 0:
                    for c in range(k):
                        var s1 = 0.0
                        var s2 = 0.0
                        for r in range(rem):
                            var vr = work.ptr.unsafe_load(r)
                            s1 += wp.unsafe_load((k + 1 + r) * nb + c) * vr
                            s2 += vp.unsafe_load((k + 1 + r) * nb + c) * vr
                        s1 *= t
                        s2 *= t
                        for r in range(rem):
                            p.unsafe_store(
                                r,
                                p.unsafe_load(r)
                                - s1 * vp.unsafe_load((k + 1 + r) * nb + c)
                                - s2 * wp.unsafe_load((k + 1 + r) * nb + c),
                            )
                var alpha = (
                    -0.5 * t * dot_vec_real[DType.float64](rem, p, work.ptr)
                )
                axpy_real[DType.float64](rem, alpha, work.ptr, p)
                for r in range(k + 1):
                    wp.unsafe_store(r * nb + k, 0.0)
                for r in range(rem):
                    wp.unsafe_store((k + 1 + r) * nb + k, p.unsafe_load(r))
            else:
                for r in range(m):
                    wp.unsafe_store(r * nb + k, 0.0)
            a.unsafe_store((gk + 1) * lda + gk, beta)

        # Level-3 trailing update: A22 -= V2 * W2^T + W2 * V2^T (only lower needed, GEMM on submatrix)
        var rem2 = m - nb
        gemm_real[DType.float64](
            False,
            True,
            rem2,
            rem2,
            nb,
            -1.0,
            vp.unsafe_offset(nb * nb),
            nb,
            wp.unsafe_offset(nb * nb),
            nb,
            1.0,
            a.unsafe_offset((j + nb) * lda + j + nb),
            lda,
        )
        gemm_real[DType.float64](
            False,
            True,
            rem2,
            rem2,
            nb,
            -1.0,
            wp.unsafe_offset(nb * nb),
            nb,
            vp.unsafe_offset(nb * nb),
            nb,
            1.0,
            a.unsafe_offset((j + nb) * lda + j + nb),
            lda,
        )
        j += nb

    _sytd2_lower(
        n - j,
        a.unsafe_offset(j * lda + j),
        lda,
        d.unsafe_offset(j),
        e.unsafe_offset(j),
        tau.unsafe_offset(j),
        work.ptr,
    )
    _ = work.count
    _ = v_mat.count
    _ = w_mat.count


def _hetd2_lower(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    lda: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    tau: Pointer[Float64, MutUntrackedOrigin],
    work: Pointer[Float64, MutUntrackedOrigin],
):
    """Unblocked complex Hermitian lower Householder tridiagonalization."""
    if n <= 0:
        return
    for i in range(n):
        a.unsafe_store(2 * (i * lda + i) + 1, 0.0)
    for i in range(n - 1):
        var rem = n - i - 1
        var eidx = 2 * ((i + 1) * lda + i)
        var res = larfg_complex[DType.float64](
            rem,
            a.unsafe_load(eidx),
            a.unsafe_load(eidx + 1),
            a.unsafe_offset(2 * ((i + 2) * lda + i)) if rem > 1 else a,
            lda,
        )
        var beta = res[0]
        var tr = res[1]
        var ti = res[2]
        e.unsafe_store(i, beta)
        tau.unsafe_store(2 * i, tr)
        tau.unsafe_store(2 * i + 1, ti)
        if tr != 0.0 or ti != 0.0:
            a.unsafe_store(eidx, 1.0)
            a.unsafe_store(eidx + 1, 0.0)
            for k in range(rem):
                var src = 2 * ((i + 1 + k) * lda + i)
                work.unsafe_store(2 * k, a.unsafe_load(src))
                work.unsafe_store(2 * k + 1, a.unsafe_load(src + 1))
            var p = work.unsafe_offset(2 * rem)
            hemv_complex[DType.float64](
                True,
                rem,
                tr,
                ti,
                a.unsafe_offset(2 * ((i + 1) * lda + i + 1)),
                lda,
                work,
                0.0,
                0.0,
                p,
            )
            var dot_vp = dotc_vec_complex[DType.float64](rem, work, p)
            # alpha = -0.5 * conj(tau) * (v^H * p) = -0.5 * |tau|^2 * (v^H A v)
            var ar = -0.5 * (tr * dot_vp[0] + ti * dot_vp[1])
            var ai = -0.5 * (tr * dot_vp[1] - ti * dot_vp[0])
            axpy_complex[DType.float64](rem, ar, ai, work, p)
            # Hermitian rank-2 update: A22 -= v * p^H + p * v^H (lower triangle)
            for r in range(rem):
                var vr = work.unsafe_load(2 * r)
                var vi = work.unsafe_load(2 * r + 1)
                var pr = p.unsafe_load(2 * r)
                var pi = p.unsafe_load(2 * r + 1)
                var row = a.unsafe_offset(2 * ((i + 1 + r) * lda + i + 1))
                for c in range(r + 1):
                    var vc_r = work.unsafe_load(2 * c)
                    var vc_i = -work.unsafe_load(2 * c + 1)  # conj(v[c])
                    var pc_r = p.unsafe_load(2 * c)
                    var pc_i = -p.unsafe_load(2 * c + 1)  # conj(p[c])
                    var dr = (vr * pc_r - vi * pc_i) + (pr * vc_r - pi * vc_i)
                    var di = (vr * pc_i + vi * pc_r) + (pr * vc_i + pi * vc_r)
                    row.unsafe_store(2 * c, row.unsafe_load(2 * c) - dr)
                    if c == r:
                        row.unsafe_store(2 * c + 1, 0.0)
                    else:
                        row.unsafe_store(
                            2 * c + 1, row.unsafe_load(2 * c + 1) - di
                        )
        a.unsafe_store(eidx, beta)
        a.unsafe_store(eidx + 1, 0.0)
        d.unsafe_store(i, a.unsafe_load(2 * (i * lda + i)))
    d.unsafe_store(n - 1, a.unsafe_load(2 * ((n - 1) * lda + n - 1)))


def _hetrd_blocked_lower(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    lda: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    tau: Pointer[Float64, MutUntrackedOrigin],
):
    """Blocked complex Hermitian lower Householder tridiagonalization."""
    if n <= 0:
        return
    var work = ScratchBuf[DType.float64](4 * n)
    if n <= _TRD_NB + 16:
        _hetd2_lower(n, a, lda, d, e, tau, work.ptr)
        _ = work.count
        return
    for i in range(n):
        a.unsafe_store(2 * (i * lda + i) + 1, 0.0)
    var nb = _TRD_NB
    var v_mat = ScratchBuf[DType.float64](2 * n * nb)
    var w_mat = ScratchBuf[DType.float64](2 * n * nb)
    var vp = v_mat.ptr
    var wp = w_mat.ptr

    var j = 0
    while j + nb < n - 16:
        var m = n - j
        for k in range(nb):
            var gk = j + k
            var rem = m - k - 1
            if k > 0:
                for r in range(k, m):
                    var aidx = 2 * ((j + r) * lda + gk)
                    var sr = a.unsafe_load(aidx)
                    var si = a.unsafe_load(aidx + 1)
                    for c in range(k):
                        var vrc = 2 * (r * nb + c)
                        var wkc = 2 * (k * nb + c)
                        var vr = vp.unsafe_load(vrc)
                        var vi = vp.unsafe_load(vrc + 1)
                        var wr = wp.unsafe_load(wkc)
                        var wi = -wp.unsafe_load(wkc + 1)
                        sr -= vr * wr - vi * wi
                        si -= vr * wi + vi * wr
                        var wrc = 2 * (r * nb + c)
                        var vkc = 2 * (k * nb + c)
                        var wr2 = wp.unsafe_load(wrc)
                        var wi2 = wp.unsafe_load(wrc + 1)
                        var vr2 = vp.unsafe_load(vkc)
                        var vi2 = -vp.unsafe_load(vkc + 1)
                        sr -= wr2 * vr2 - wi2 * vi2
                        si -= wr2 * vi2 + wi2 * vr2
                    a.unsafe_store(aidx, sr)
                    a.unsafe_store(aidx + 1, 0.0 if r == k else si)
            d.unsafe_store(gk, a.unsafe_load(2 * (gk * lda + gk)))
            var eidx = 2 * ((gk + 1) * lda + gk)
            var res = larfg_complex[DType.float64](
                rem,
                a.unsafe_load(eidx),
                a.unsafe_load(eidx + 1),
                a.unsafe_offset(2 * ((gk + 2) * lda + gk)) if rem > 1 else a,
                lda,
            )
            var beta = res[0]
            var tr = res[1]
            var ti = res[2]
            e.unsafe_store(gk, beta)
            tau.unsafe_store(2 * gk, tr)
            tau.unsafe_store(2 * gk + 1, ti)
            a.unsafe_store(eidx, 1.0)
            a.unsafe_store(eidx + 1, 0.0)
            for r in range(k + 1):
                vp.unsafe_store(2 * (r * nb + k), 0.0)
                vp.unsafe_store(2 * (r * nb + k) + 1, 0.0)
            for r in range(k + 1, m):
                var src = 2 * ((j + r) * lda + gk)
                var vr = a.unsafe_load(src)
                var vi = a.unsafe_load(src + 1)
                vp.unsafe_store(2 * (r * nb + k), vr)
                vp.unsafe_store(2 * (r * nb + k) + 1, vi)
                work.ptr.unsafe_store(2 * (r - k - 1), vr)
                work.ptr.unsafe_store(2 * (r - k - 1) + 1, vi)
            var p = work.ptr.unsafe_offset(2 * rem)
            if tr != 0.0 or ti != 0.0:
                hemv_complex[DType.float64](
                    True,
                    rem,
                    tr,
                    ti,
                    a.unsafe_offset(2 * ((gk + 1) * lda + gk + 1)),
                    lda,
                    work.ptr,
                    0.0,
                    0.0,
                    p,
                )
                if k > 0:
                    for c in range(k):
                        var s1r = 0.0
                        var s1i = 0.0
                        var s2r = 0.0
                        var s2i = 0.0
                        for r in range(rem):
                            var vr = work.ptr.unsafe_load(2 * r)
                            var vi = work.ptr.unsafe_load(2 * r + 1)
                            var widx = 2 * ((k + 1 + r) * nb + c)
                            var wr = wp.unsafe_load(widx)
                            var wi = -wp.unsafe_load(widx + 1)
                            s1r += wr * vr - wi * vi
                            s1i += wr * vi + wi * vr
                            var vr2 = vp.unsafe_load(widx)
                            var vi2 = -vp.unsafe_load(widx + 1)
                            s2r += vr2 * vr - vi2 * vi
                            s2i += vr2 * vi + vi2 * vr
                        # Multiply s1, s2 by tau
                        var t1r = tr * s1r - ti * s1i
                        var t1i = tr * s1i + ti * s1r
                        var t2r = tr * s2r - ti * s2i
                        var t2i = tr * s2i + ti * s2r
                        for r in range(rem):
                            var widx = 2 * ((k + 1 + r) * nb + c)
                            var vr_c = vp.unsafe_load(widx)
                            var vi_c = vp.unsafe_load(widx + 1)
                            var wr_c = wp.unsafe_load(widx)
                            var wi_c = wp.unsafe_load(widx + 1)
                            p.unsafe_store(
                                2 * r,
                                p.unsafe_load(2 * r)
                                - (vr_c * t1r - vi_c * t1i)
                                - (wr_c * t2r - wi_c * t2i),
                            )
                            p.unsafe_store(
                                2 * r + 1,
                                p.unsafe_load(2 * r + 1)
                                - (vr_c * t1i + vi_c * t1r)
                                - (wr_c * t2i + wi_c * t2r),
                            )
                var dot_vp = dotc_vec_complex[DType.float64](rem, work.ptr, p)
                var ar = -0.5 * (tr * dot_vp[0] + ti * dot_vp[1])
                var ai = -0.5 * (tr * dot_vp[1] - ti * dot_vp[0])
                axpy_complex[DType.float64](rem, ar, ai, work.ptr, p)
                for r in range(k + 1):
                    wp.unsafe_store(2 * (r * nb + k), 0.0)
                    wp.unsafe_store(2 * (r * nb + k) + 1, 0.0)
                for r in range(rem):
                    wp.unsafe_store(
                        2 * ((k + 1 + r) * nb + k), p.unsafe_load(2 * r)
                    )
                    wp.unsafe_store(
                        2 * ((k + 1 + r) * nb + k) + 1, p.unsafe_load(2 * r + 1)
                    )
            else:
                for r in range(m):
                    wp.unsafe_store(2 * (r * nb + k), 0.0)
                    wp.unsafe_store(2 * (r * nb + k) + 1, 0.0)
            a.unsafe_store(eidx, beta)
            a.unsafe_store(eidx + 1, 0.0)

        var rem2 = m - nb
        gemm_complex[DType.float64](
            OP_N,
            OP_H,
            rem2,
            rem2,
            nb,
            -1.0,
            0.0,
            vp.unsafe_offset(2 * nb * nb),
            nb,
            wp.unsafe_offset(2 * nb * nb),
            nb,
            1.0,
            0.0,
            a.unsafe_offset(2 * ((j + nb) * lda + j + nb)),
            lda,
        )
        gemm_complex[DType.float64](
            OP_N,
            OP_H,
            rem2,
            rem2,
            nb,
            -1.0,
            0.0,
            wp.unsafe_offset(2 * nb * nb),
            nb,
            vp.unsafe_offset(2 * nb * nb),
            nb,
            1.0,
            0.0,
            a.unsafe_offset(2 * ((j + nb) * lda + j + nb)),
            lda,
        )
        j += nb

    _hetd2_lower(
        n - j,
        a.unsafe_offset(2 * (j * lda + j)),
        lda,
        d.unsafe_offset(j),
        e.unsafe_offset(j),
        tau.unsafe_offset(2 * j),
        work.ptr,
    )
    _ = work.count
    _ = v_mat.count
    _ = w_mat.count


# ---------------------------------------------------------------------------
# Stage 2 (Symmetric Tridiagonal): STERF, STEQR (row-major Z^T AVX2), Cuppen STEDC
# ---------------------------------------------------------------------------


def _steqr_impl(
    n: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    compute_z: Bool,
    zt: Pointer[Float64, MutUntrackedOrigin],
    ldzt: Int,
) raises:
    """Implicit QL/QR tridiagonal eigensolver (``zt`` stores eigenvectors in rows for AVX2).
    """
    if n <= 0:
        return
    if compute_z:
        for i in range(n):
            for j in range(n):
                zt.unsafe_store(i * ldzt + j, 1.0 if i == j else 0.0)
    if n == 1:
        return

    # Scale matrix to avoid overflow/underflow
    var anorm: Float64 = 0.0
    for i in range(n):
        var ad = abs(d.unsafe_load(i))
        if is_nan_f64(ad):
            return
        if ad > anorm:
            anorm = ad
    for i in range(n - 1):
        var ae = abs(e.unsafe_load(i))
        if is_nan_f64(ae):
            return
        if ae > anorm:
            anorm = ae
    if anorm == 0.0:
        return

    var max_iter = 30 * n
    var total_iter = 0
    var l = 0
    while l < n:
        var m = l
        while m < n - 1:
            var dd = abs(d.unsafe_load(m)) + abs(d.unsafe_load(m + 1))
            if abs(e.unsafe_load(m)) <= EPS_F64 * dd:
                e.unsafe_store(m, 0.0)
                break
            m += 1
        if m == l:
            l += 1
            continue
        if total_iter >= max_iter:
            raise_eig_nonconvergence()
        total_iter += 1

        # Wilkinson shift on leading 2x2 of [l..m] (QL algorithm)
        var g = (d.unsafe_load(l + 1) - d.unsafe_load(l)) / (
            2.0 * e.unsafe_load(l)
        )
        var r = dlapy2(g, 1.0)
        g = (
            d.unsafe_load(m)
            - d.unsafe_load(l)
            + e.unsafe_load(l) / (g + libm_copysign(r, g))
        )
        var s = 1.0
        var c = 1.0
        var p = 0.0
        var broke = False
        for rev in range(m - l):
            var i = m - 1 - rev
            var f = s * e.unsafe_load(i)
            var b = c * e.unsafe_load(i)
            var rot = _dlartg(g, f)
            c = rot[0]
            s = rot[1]
            r = rot[2]
            if i != m - 1:
                e.unsafe_store(i + 1, r)
            if r == 0.0:
                d.unsafe_store(i + 1, d.unsafe_load(i + 1) - p)
                e.unsafe_store(m, 0.0)
                broke = True
                break
            g = d.unsafe_load(i + 1) - p
            r = (d.unsafe_load(i) - g) * s + 2.0 * c * b
            p = s * r
            d.unsafe_store(i + 1, g + p)
            g = c * r - b
            if compute_z:
                # Rotate rows i and i+1 of zt with contiguous AVX2 FMA!
                var r0 = zt.unsafe_offset(i * ldzt)
                var r1 = zt.unsafe_offset((i + 1) * ldzt)
                var cv = SIMD[DType.float64, 4](c)
                var sv = SIMD[DType.float64, 4](s)
                var col = 0
                while col + 4 <= n:
                    var v0 = r0.unsafe_load[width=4](col)
                    var v1 = r1.unsafe_load[width=4](col)
                    r1.unsafe_store[width=4](col, sv.fma(v0, cv * v1))
                    r0.unsafe_store[width=4](col, cv.fma(v0, (-sv) * v1))
                    col += 4
                while col < n:
                    var v0 = r0.unsafe_load(col)
                    var v1 = r1.unsafe_load(col)
                    r1.unsafe_store(col, s * v0 + c * v1)
                    r0.unsafe_store(col, c * v0 - s * v1)
                    col += 1
        if not broke:
            d.unsafe_store(l, d.unsafe_load(l) - p)
            e.unsafe_store(l, g)
            e.unsafe_store(m, 0.0)


def _secular_eval(
    k: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    z2: Pointer[Float64, MutUntrackedOrigin],
    rho: Float64,
    origin: Float64,
    eta: Float64,
) -> Tuple[Float64, Float64, Float64]:
    """Evaluate shifted secular function ``f(origin + eta)``, ``f'``, and magnitude bound.
    """
    var f = 1.0
    var df = 0.0
    var err_b = 1.0
    for j in range(k):
        var denom = (d.unsafe_load(j) - origin) - eta
        var term = z2.unsafe_load(j) / denom
        var rterm = rho * term
        f += rterm
        err_b += abs(rterm)
        df += rterm / denom
    return (f, df, err_b)


def _solve_secular_root(
    k: Int,
    idx: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    z2: Pointer[Float64, MutUntrackedOrigin],
    rho: Float64,
    z_norm2: Float64,
) -> Tuple[Bool, Float64, Float64]:
    """Solve ``1 + rho * sum z2[j]/(d[j] - lam) = 0`` for root ``idx`` in ``(d[idx], d[idx+1])``.

    Returns ``(ok, origin, eta)`` where ``lam = origin + eta``.
    """
    var is_last = idx == k - 1
    var origin: Float64
    var lo: Float64
    var hi: Float64
    if is_last:
        origin = d.unsafe_load(idx)
        lo = 0.0
        hi = rho * z_norm2
        # Check midpoint
        var mid = 0.5 * hi
        var ev_mid = _secular_eval(k, d, z2, rho, origin, mid)
        if ev_mid[0] > 0.0:
            hi = mid
        else:
            lo = mid
    else:
        var d0 = d.unsafe_load(idx)
        var d1 = d.unsafe_load(idx + 1)
        var gap = d1 - d0
        var mid_val = 0.5 * gap
        var ev_mid = _secular_eval(k, d, z2, rho, d0, mid_val)
        if ev_mid[0] >= 0.0:
            origin = d0
            lo = 0.0
            hi = mid_val
        else:
            origin = d1
            lo = -mid_val
            hi = 0.0

    var eta = 0.5 * (lo + hi)
    for _ in range(100):
        var ev = _secular_eval(k, d, z2, rho, origin, eta)
        var f = ev[0]
        var df = ev[1]
        var err_b = ev[2]
        if is_nan_f64(f) or is_nan_f64(df):
            return (False, origin, eta)
        if f > 0.0:
            hi = eta
        else:
            lo = eta
        var tol = 4.0 * EPS_F64 * (abs(eta) if abs(eta) > 1e-300 else 1e-300)
        if (hi - lo) <= tol or abs(f) <= 4.0 * EPS_F64 * err_b:
            return (True, origin, eta)
        var cand = eta - f / df if df > 0.0 else 0.5 * (lo + hi)
        if cand <= lo or cand >= hi or is_nan_f64(cand):
            cand = 0.5 * (lo + hi)
        eta = cand
    return (True, origin, 0.5 * (lo + hi))


def _stedc_recursive(
    n: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    q: Pointer[Float64, MutUntrackedOrigin],
    ldq: Int,
) raises -> Bool:
    """Cuppen Divide-and-Conquer tridiagonal eigensolver (columns of ``q`` are eigenvectors).

    Returns ``False`` if a secular step triggers fallback to ``_steqr_impl``.
    """
    if n <= _STEDC_CUTOFF:
        var zt = ScratchBuf[DType.float64](n * n)
        _steqr_impl(n, d, e, True, zt.ptr, n)
        # Transpose zt (rows=evecs) into q (cols=evecs)
        for i in range(n):
            for j in range(n):
                q.unsafe_store(i * ldq + j, zt.ptr.unsafe_load(j * n + i))
        _ = zt.count
        return True

    var m = n // 2
    var n2 = n - m
    var rho = e.unsafe_load(m - 1)
    if rho == 0.0:
        # Exact split!
        for i in range(n):
            for j in range(n):
                q.unsafe_store(i * ldq + j, 0.0)
        var ok1 = _stedc_recursive(m, d, e, q, ldq)
        var ok2 = _stedc_recursive(
            n2,
            d.unsafe_offset(m),
            e.unsafe_offset(m),
            q.unsafe_offset(m * ldq + m),
            ldq,
        )
        return ok1 and ok2

    var abs_rho = abs(rho)
    var sgn_rho = 1.0 if rho >= 0.0 else -1.0
    d.unsafe_store(m - 1, d.unsafe_load(m - 1) - abs_rho)
    d.unsafe_store(m, d.unsafe_load(m) - abs_rho)

    var q1 = ScratchBuf[DType.float64](m * m)
    var q2 = ScratchBuf[DType.float64](n2 * n2)
    if not _stedc_recursive(m, d, e, q1.ptr, m):
        _ = q1.count
        _ = q2.count
        return False
    if not _stedc_recursive(
        n2, d.unsafe_offset(m), e.unsafe_offset(m), q2.ptr, n2
    ):
        _ = q1.count
        _ = q2.count
        return False

    # Build z vector: z[0..m) = sgn_rho * last row of Q1 / sqrt(2), z[m..n) = first row of Q2 / sqrt(2)
    var inv_s2 = 1.0 / sqrt(2.0)
    var z_buf = ScratchBuf[DType.float64](n)
    var col_src = IntScratch(n)  # 0 => left (Q1), 1 => right (Q2)
    var col_idx = IntScratch(n)  # column index inside Q1 or Q2
    for j in range(m):
        z_buf.ptr.unsafe_store(
            j, sgn_rho * q1.ptr.unsafe_load((m - 1) * m + j) * inv_s2
        )
        col_src.ptr.unsafe_store(j, 0)
        col_idx.ptr.unsafe_store(j, j)
    for j in range(n2):
        z_buf.ptr.unsafe_store(m + j, q2.ptr.unsafe_load(j) * inv_s2)
        col_src.ptr.unsafe_store(m + j, 1)
        col_idx.ptr.unsafe_store(m + j, j)

    var rho_eff = 2.0 * abs_rho
    # Assemble block-diagonal Q_perm into q sorted by ascending d
    var perm = IntScratch(n)
    sort_asc_with_perm(d, perm.ptr, n)
    var z_sorted = ScratchBuf[DType.float64](n)
    var src_sorted = IntScratch(n)
    for j in range(n):
        var p = perm.ptr.unsafe_load(j)
        z_sorted.ptr.unsafe_store(j, z_buf.ptr.unsafe_load(p))
        src_sorted.ptr.unsafe_store(j, col_src.ptr.unsafe_load(p))
        var ci = col_idx.ptr.unsafe_load(p)
        if col_src.ptr.unsafe_load(p) == 0:
            for i in range(m):
                q.unsafe_store(i * ldq + j, q1.ptr.unsafe_load(i * m + ci))
            for i in range(m, n):
                q.unsafe_store(i * ldq + j, 0.0)
        else:
            for i in range(m):
                q.unsafe_store(i * ldq + j, 0.0)
            for i in range(n2):
                q.unsafe_store(
                    (m + i) * ldq + j, q2.ptr.unsafe_load(i * n2 + ci)
                )
    _ = q1.count
    _ = q2.count
    _ = z_buf.count
    _ = col_src.count
    _ = col_idx.count
    _ = perm.count

    # Compute tolerance for deflation
    var dmax: Float64 = 0.0
    var zmax: Float64 = 0.0
    for i in range(n):
        var ad = abs(d.unsafe_load(i))
        var az = abs(z_sorted.ptr.unsafe_load(i))
        if ad > dmax:
            dmax = ad
        if az > zmax:
            zmax = az
    var tol = 8.0 * EPS_F64 * (dmax if dmax > zmax else zmax)

    # Deflation pass (LAPACK DLAED2)
    var active = IntScratch(n)
    var deflated = IntScratch(n)
    var k_act = 0
    var k_def = 0
    for i in range(n):
        var zi = z_sorted.ptr.unsafe_load(i)
        if abs(rho_eff * zi) <= tol:
            deflated.ptr.unsafe_store(k_def, i)
            k_def += 1
        elif (
            k_act > 0
            and abs(
                d.unsafe_load(i)
                - d.unsafe_load(active.ptr.unsafe_load(k_act - 1))
            )
            <= tol
        ):
            # Close eigenvalue: Givens rotation zeroes z[prev] and keeps i active
            var prev = active.ptr.unsafe_load(k_act - 1)
            var zp = z_sorted.ptr.unsafe_load(prev)
            var rot = _dlartg(zi, zp)
            var c = rot[0]
            var s = rot[1]
            var r = rot[2]
            z_sorted.ptr.unsafe_store(i, r)
            z_sorted.ptr.unsafe_store(prev, 0.0)
            # Rotate columns prev and i of q: [q_prev, q_i] = [q_prev, q_i] * [c -s; s c]
            for row in range(n):
                var vp = q.unsafe_load(row * ldq + prev)
                var vi = q.unsafe_load(row * ldq + i)
                q.unsafe_store(row * ldq + prev, c * vp - s * vi)
                q.unsafe_store(row * ldq + i, s * vp + c * vi)
            deflated.ptr.unsafe_store(k_def, prev)
            k_def += 1
            active.ptr.unsafe_store(k_act - 1, i)
        else:
            active.ptr.unsafe_store(k_act, i)
            k_act += 1

    if k_act == 0:
        _ = z_sorted.count
        _ = src_sorted.count
        _ = active.count
        _ = deflated.count
        return True

    # Build compact active arrays d_act, z_act, z2_act
    var d_act = ScratchBuf[DType.float64](k_act)
    var z_act = ScratchBuf[DType.float64](k_act)
    var z2_act = ScratchBuf[DType.float64](k_act)
    var z_norm2: Float64 = 0.0
    for j in range(k_act):
        var idx = active.ptr.unsafe_load(j)
        d_act.ptr.unsafe_store(j, d.unsafe_load(idx))
        var zv = z_sorted.ptr.unsafe_load(idx)
        z_act.ptr.unsafe_store(j, zv)
        z2_act.ptr.unsafe_store(j, zv * zv)
        z_norm2 += zv * zv

    # Solve secular roots (origin[j] + eta[j])
    var origins = ScratchBuf[DType.float64](k_act)
    var etas = ScratchBuf[DType.float64](k_act)
    var lams = ScratchBuf[DType.float64](k_act)
    for j in range(k_act):
        var sr = _solve_secular_root(
            k_act, j, d_act.ptr, z2_act.ptr, rho_eff, z_norm2
        )
        if not sr[0]:
            _ = d_act.count
            _ = z_act.count
            _ = z2_act.count
            _ = origins.count
            _ = etas.count
            _ = lams.count
            _ = z_sorted.count
            _ = src_sorted.count
            _ = active.count
            _ = deflated.count
            return False
        origins.ptr.unsafe_store(j, sr[1])
        etas.ptr.unsafe_store(j, sr[2])
        lams.ptr.unsafe_store(j, sr[1] + sr[2])

    # Gu-Eisenstat Lowener perturbed weights z_hat[i]
    var z_hat = ScratchBuf[DType.float64](k_act)
    for i in range(k_act):
        var di = d_act.ptr.unsafe_load(i)
        var prod_val = (
            origins.ptr.unsafe_load(k_act - 1) - di
        ) + etas.ptr.unsafe_load(k_act - 1)
        for l in range(k_act - 1):
            var num = (origins.ptr.unsafe_load(l) - di) + etas.ptr.unsafe_load(
                l
            )
            var den = d_act.ptr.unsafe_load(l if l < i else (l + 1)) - di
            prod_val *= num / den
        var mag = sqrt(abs(prod_val) / rho_eff)
        z_hat.ptr.unsafe_store(
            i, mag if z_act.ptr.unsafe_load(i) >= 0.0 else -mag
        )

    # Form secular eigenvector matrix U (k_act x k_act)
    var u_mat = ScratchBuf[DType.float64](k_act * k_act)
    for l in range(k_act):
        var org = origins.ptr.unsafe_load(l)
        var et = etas.ptr.unsafe_load(l)
        var nrm2: Float64 = 0.0
        for i in range(k_act):
            var diff = (d_act.ptr.unsafe_load(i) - org) - et
            var val = z_hat.ptr.unsafe_load(i) / diff
            u_mat.ptr.unsafe_store(i * k_act + l, val)
            nrm2 += val * val
        var inv_nrm = 1.0 / sqrt(nrm2)
        for i in range(k_act):
            u_mat.ptr.unsafe_store(
                i * k_act + l, u_mat.ptr.unsafe_load(i * k_act + l) * inv_nrm
            )

    # Extract active columns of Q (n x k_act) and multiply Q_act * U via Level-3 GEMM!
    var q_act = ScratchBuf[DType.float64](n * k_act)
    var q_merged = ScratchBuf[DType.float64](n * k_act)
    for row in range(n):
        for j in range(k_act):
            var idx = active.ptr.unsafe_load(j)
            q_act.ptr.unsafe_store(
                row * k_act + j, q.unsafe_load(row * ldq + idx)
            )
    gemm_real[DType.float64](
        False,
        False,
        n,
        k_act,
        k_act,
        1.0,
        q_act.ptr,
        k_act,
        u_mat.ptr,
        k_act,
        0.0,
        q_merged.ptr,
        k_act,
    )
    # Write merged active columns & eigenvalues back
    for j in range(k_act):
        var idx = active.ptr.unsafe_load(j)
        d.unsafe_store(idx, lams.ptr.unsafe_load(j))
        for row in range(n):
            q.unsafe_store(
                row * ldq + idx, q_merged.ptr.unsafe_load(row * k_act + j)
            )

    _ = q_act.count
    _ = q_merged.count
    _ = u_mat.count
    _ = z_hat.count
    _ = d_act.count
    _ = z_act.count
    _ = z2_act.count
    _ = origins.count
    _ = etas.count
    _ = lams.count
    _ = z_sorted.count
    _ = src_sorted.count
    _ = active.count
    _ = deflated.count
    return True


def _solve_tridiag_eigh(
    n: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    compute_z: Bool,
    z: Pointer[Float64, MutUntrackedOrigin],
    ldz: Int,
) raises:
    """Solve real symmetric tridiagonal eigenproblem (``STEDC`` > 64, ``STEQR`` <= 64) and sort ascending.
    """
    if n <= 0:
        return
    if not compute_z:
        _steqr_impl(n, d, e, False, z, ldz)
        var perm = IntScratch(n)
        sort_asc_with_perm(d, perm.ptr, n)
        _ = perm.count
        return
    var use_dc = n > _STEDC_CUTOFF
    if use_dc:
        var d_bak = ScratchBuf[DType.float64](n)
        var e_bak = ScratchBuf[DType.float64](n)
        for i in range(n):
            d_bak.ptr.unsafe_store(i, d.unsafe_load(i))
        for i in range(n - 1):
            e_bak.ptr.unsafe_store(i, e.unsafe_load(i))
        var ok = _stedc_recursive(n, d, e, z, ldz)
        if not ok:
            for i in range(n):
                d.unsafe_store(i, d_bak.ptr.unsafe_load(i))
            for i in range(n - 1):
                e.unsafe_store(i, e_bak.ptr.unsafe_load(i))
            var zt = ScratchBuf[DType.float64](n * n)
            _steqr_impl(n, d, e, True, zt.ptr, n)
            for i in range(n):
                for j in range(n):
                    z.unsafe_store(i * ldz + j, zt.ptr.unsafe_load(j * n + i))
            _ = zt.count
        _ = d_bak.count
        _ = e_bak.count
    else:
        var zt = ScratchBuf[DType.float64](n * n)
        _steqr_impl(n, d, e, True, zt.ptr, n)
        for i in range(n):
            for j in range(n):
                z.unsafe_store(i * ldz + j, zt.ptr.unsafe_load(j * n + i))
        _ = zt.count

    # Sort eigenvalues ascending and permute columns of z
    var perm = IntScratch(n)
    sort_asc_with_perm(d, perm.ptr, n)
    var z_copy = ScratchBuf[DType.float64](n * n)
    for i in range(n):
        for j in range(n):
            z_copy.ptr.unsafe_store(i * n + j, z.unsafe_load(i * ldz + j))
    for i in range(n):
        for j in range(n):
            var p = perm.ptr.unsafe_load(j)
            z.unsafe_store(i * ldz + j, z_copy.ptr.unsafe_load(i * n + p))
    _ = z_copy.count
    _ = perm.count


# ---------------------------------------------------------------------------
# Public API: eigh & eigvalsh
# ---------------------------------------------------------------------------


def _parse_uplo(uplo: String) raises -> Bool:
    """Validate ``UPLO`` ('L'/'l' -> False, 'U'/'u' -> True)."""
    if uplo == "L" or uplo == "l":
        return False
    if uplo == "U" or uplo == "u":
        return True
    raise value_error("UPLO argument must be 'L' or 'U'")


def _eigh_single_real(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    upper: Bool,
    compute_v: Bool,
    w: Pointer[Float64, MutUntrackedOrigin],
    v: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Solve one ``n x n`` real symmetric eigenproblem in Float64."""
    if n <= 0:
        return
    if n == 1:
        w.unsafe_store(0, a.unsafe_load(0))
        if compute_v:
            v.unsafe_store(0, 1.0)
        return
    # Mirror upper triangle into lower triangle when UPLO='U'
    if upper:
        for i in range(n):
            for j in range(i):
                a.unsafe_store(i * n + j, a.unsafe_load(j * n + i))
    # Check for NaN/Inf in lower triangle (match NumPy: propagate NaN)
    var has_bad = False
    for i in range(n):
        for j in range(i + 1):
            if not is_finite_f64(a.unsafe_load(i * n + j)):
                has_bad = True
                break
        if has_bad:
            break
    if has_bad:
        # Handle diagonal NaN vs off-diagonal NaN/Inf safely without hanging
        var off_bad = False
        for i in range(n):
            for j in range(i):
                if not is_finite_f64(a.unsafe_load(i * n + j)):
                    off_bad = True
                    break
            if off_bad:
                break
        if off_bad:
            for i in range(n):
                w.unsafe_store(i, NAN_F64)
                if compute_v:
                    for j in range(n):
                        v.unsafe_store(i * n + j, NAN_F64)
            return
        # Diagonal-only NaN: return diagonal directly (matches NumPy eigh(nan_diag))
        for i in range(n):
            w.unsafe_store(i, a.unsafe_load(i * n + i))
            if compute_v:
                for j in range(n):
                    v.unsafe_store(i * n + j, 1.0 if i == j else 0.0)
        return

    var e = ScratchBuf[DType.float64](n)
    var tau = ScratchBuf[DType.float64](n)
    _sytrd_blocked_lower(n, a, n, w, e.ptr, tau.ptr)
    _solve_tridiag_eigh(n, w, e.ptr, compute_v, v, n)
    if compute_v and n > 2:
        # Back-transform V[1:n, :] <- Q * V[1:n, :] via blocked ORMQR!
        ormqr_left_real[DType.float64](
            False,
            n - 1,
            n,
            n - 1,
            a.unsafe_offset(n),
            n,
            tau.ptr,
            v.unsafe_offset(n),
            n,
        )
    _ = e.count
    _ = tau.count


def _eigh_single_complex(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    upper: Bool,
    compute_v: Bool,
    w: Pointer[Float64, MutUntrackedOrigin],
    v: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Solve one ``n x n`` complex Hermitian eigenproblem in Complex128."""
    if n <= 0:
        return
    if n == 1:
        w.unsafe_store(0, a.unsafe_load(0))
        if compute_v:
            v.unsafe_store(0, 1.0)
            v.unsafe_store(1, 0.0)
        return
    if upper:
        for i in range(n):
            a.unsafe_store(2 * (i * n + i) + 1, 0.0)
            for j in range(i):
                var src = 2 * (j * n + i)
                var dst = 2 * (i * n + j)
                a.unsafe_store(dst, a.unsafe_load(src))
                a.unsafe_store(dst + 1, -a.unsafe_load(src + 1))
    else:
        for i in range(n):
            a.unsafe_store(2 * (i * n + i) + 1, 0.0)
    # Non-finite guard on lower triangle
    var has_bad = False
    for i in range(n):
        for j in range(i + 1):
            var idx = 2 * (i * n + j)
            if not is_finite_f64(a.unsafe_load(idx)) or not is_finite_f64(
                a.unsafe_load(idx + 1)
            ):
                has_bad = True
                break
        if has_bad:
            break
    if has_bad:
        for i in range(n):
            w.unsafe_store(i, NAN_F64)
            if compute_v:
                for j in range(n):
                    v.unsafe_store(2 * (i * n + j), NAN_F64)
                    v.unsafe_store(2 * (i * n + j) + 1, NAN_F64)
        return

    var e = ScratchBuf[DType.float64](n)
    var tau = ScratchBuf[DType.float64](2 * n)
    _hetrd_blocked_lower(n, a, n, w, e.ptr, tau.ptr)
    var z_real = ScratchBuf[DType.float64](n * n if compute_v else 1)
    _solve_tridiag_eigh(n, w, e.ptr, compute_v, z_real.ptr, n)
    if compute_v:
        for i in range(n * n):
            v.unsafe_store(2 * i, z_real.ptr.unsafe_load(i))
            v.unsafe_store(2 * i + 1, 0.0)
        if n > 1:
            unmqr_left_complex[DType.float64](
                False,
                n - 1,
                n,
                n - 1,
                a.unsafe_offset(2 * n),
                n,
                tau.ptr,
                v.unsafe_offset(2 * n),
                n,
            )
    _ = z_real.count
    _ = e.count
    _ = tau.count


def eigh(a: NDArray, UPLO: String = "L") raises -> EighResult:
    """Compute eigenvalues and eigenvectors of a real symmetric or complex Hermitian array.
    """
    var upper = _parse_uplo(UPLO)
    assert_stacked_square(a)
    var res_code = common_type_1(a)
    var real_code = real_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var w_shape = batch.copy()
    w_shape.append(m)
    var v_shape = batch.copy()
    v_shape.append(m)
    v_shape.append(m)

    var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
    var w_f64 = empty_result(w_shape, DTypeCode.FLOAT64)
    var v_work = empty_result(v_shape, work_code)
    if shape_size(batch) > 0 and m > 0:
        var a_work = cast_work(a, work_code)
        var bstrides = prefix_strides(a_work, nd - 2)
        var batch_count = shape_size(batch)
        var batch_ndim = len(batch)
        var index = List[Int](length=batch_ndim, fill=0)
        var rs = a_work.stride(nd - 2)
        var cs = a_work.stride(nd - 1)
        if not is_cplx:
            var a_buf = ScratchBuf[DType.float64](m * m)
            var w_buf = ScratchBuf[DType.float64](m)
            var v_buf = ScratchBuf[DType.float64](m * m)
            for cell in range(batch_count):
                var aoff = a_work.offset() + offset_at(
                    index, bstrides, batch_ndim
                )
                copy_mat_in_real[DType.float64](
                    a_work, aoff, m, m, rs, cs, a_buf.ptr
                )
                _eigh_single_real(
                    m, a_buf.ptr, upper, True, w_buf.ptr, v_buf.ptr
                )
                copy_mat_out_real[DType.float64](
                    w_buf.ptr, 1, m, w_f64, w_f64.offset() + cell * m * 8
                )
                copy_mat_out_real[DType.float64](
                    v_buf.ptr, m, m, v_work, v_work.offset() + cell * m * m * 8
                )
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_buf.count
            _ = w_buf.count
            _ = v_buf.count
        else:
            var a_buf = ScratchBuf[DType.float64](2 * m * m)
            var w_buf = ScratchBuf[DType.float64](m)
            var v_buf = ScratchBuf[DType.float64](2 * m * m)
            for cell in range(batch_count):
                var aoff = a_work.offset() + offset_at(
                    index, bstrides, batch_ndim
                )
                copy_mat_in_complex[DType.float64](
                    a_work, aoff, m, m, rs, cs, a_buf.ptr
                )
                _eigh_single_complex(
                    m, a_buf.ptr, upper, True, w_buf.ptr, v_buf.ptr
                )
                copy_mat_out_real[DType.float64](
                    w_buf.ptr, 1, m, w_f64, w_f64.offset() + cell * m * 8
                )
                copy_mat_out_complex[DType.float64](
                    v_buf.ptr, m, m, v_work, v_work.offset() + cell * m * m * 16
                )
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_buf.count
            _ = w_buf.count
            _ = v_buf.count

    var w_out = cast_work(w_f64, real_code)
    var v_out = cast_work(v_work, res_code)
    return EighResult(w_out^, v_out^)


def eigvalsh(a: NDArray, UPLO: String = "L") raises -> NDArray:
    """Compute eigenvalues of a real symmetric or complex Hermitian array."""
    var upper = _parse_uplo(UPLO)
    assert_stacked_square(a)
    var res_code = common_type_1(a)
    var real_code = real_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var w_shape = batch.copy()
    w_shape.append(m)
    var w_f64 = empty_result(w_shape, DTypeCode.FLOAT64)
    if shape_size(batch) > 0 and m > 0:
        var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
        var a_work = cast_work(a, work_code)
        var bstrides = prefix_strides(a_work, nd - 2)
        var batch_count = shape_size(batch)
        var batch_ndim = len(batch)
        var index = List[Int](length=batch_ndim, fill=0)
        var rs = a_work.stride(nd - 2)
        var cs = a_work.stride(nd - 1)
        var dummy = ScratchBuf[DType.float64](2)
        if not is_cplx:
            var a_buf = ScratchBuf[DType.float64](m * m)
            var w_buf = ScratchBuf[DType.float64](m)
            for cell in range(batch_count):
                var aoff = a_work.offset() + offset_at(
                    index, bstrides, batch_ndim
                )
                copy_mat_in_real[DType.float64](
                    a_work, aoff, m, m, rs, cs, a_buf.ptr
                )
                _eigh_single_real(
                    m, a_buf.ptr, upper, False, w_buf.ptr, dummy.ptr
                )
                copy_mat_out_real[DType.float64](
                    w_buf.ptr, 1, m, w_f64, w_f64.offset() + cell * m * 8
                )
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_buf.count
            _ = w_buf.count
        else:
            var a_buf = ScratchBuf[DType.float64](2 * m * m)
            var w_buf = ScratchBuf[DType.float64](m)
            for cell in range(batch_count):
                var aoff = a_work.offset() + offset_at(
                    index, bstrides, batch_ndim
                )
                copy_mat_in_complex[DType.float64](
                    a_work, aoff, m, m, rs, cs, a_buf.ptr
                )
                _eigh_single_complex(
                    m, a_buf.ptr, upper, False, w_buf.ptr, dummy.ptr
                )
                copy_mat_out_real[DType.float64](
                    w_buf.ptr, 1, m, w_f64, w_f64.offset() + cell * m * 8
                )
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_buf.count
            _ = w_buf.count
        _ = dummy.count
    return cast_work(w_f64, real_code)
