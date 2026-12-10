"""Symmetric/Hermitian (``eigh``/``eigvalsh``) and general (``eig``/``eigvals``) eigensolvers.

Implements:

* ``eigh`` / ``eigvalsh``: blocked Householder tridiagonalization
  (``SYTRD``/``HETRD``) -> implicit QL/QR (``STERF``/``STEQR``) and Cuppen
  Divide-and-Conquer (``STEDC`` with Borges-Gragg rational secular solver +
  Gu-Eisenstat Lowener eigenvector reconstruction + Level-3 ``GEMM`` merge) ->
  blocked ``ORMTR``/``UNMTR`` back-transformation;
* ``eig`` / ``eigvals``: Osborne radix-2 balancing (``GEBAL``) -> blocked
  upper Hessenberg reduction (``GEHRD``) -> Francis implicit double-shift real
  QR / complex shifted QR (``HSEQR``) -> quasi-triangular/triangular
  eigenvector back-substitution (``TREVC``) + ``GEBAK`` + unit normalization.

Internal working precision is ``float64``/``complex128`` cast back to the
resolved output dtype (Divergence ``LA-D7``). ``eig``/``eigvals`` always
return complex arrays matching NumPy 2.5.5.
"""

from std.collections import List
from std.math import abs, sqrt
from std.memory import Pointer
from std.sys import size_of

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
    nrm2_complex,
    nrm2_real,
    scal_complex,
    scal_real,
    symv_real,
)
from mojito.linalg._common import (
    EPS_F64,
    NAN_F64,
    OP_H,
    OP_N,
    OP_T,
    SAFMIN_F64,
    EigResult,
    EighResult,
    IntScratch,
    ScratchBuf,
    advance_odometer,
    assert_finite,
    assert_stacked_square,
    cast_work,
    cdiv,
    common_type_1,
    complex_type_code,
    copy_mat_in_complex,
    copy_mat_in_real,
    copy_mat_out_complex,
    copy_mat_out_real,
    csqrt_f64,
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


# ---------------------------------------------------------------------------
# General Real Nonsymmetric Eigensolver (GEBAL -> GEHRD -> Francis HSEQR -> TREVC -> GEBAK)
# ---------------------------------------------------------------------------


def _dgebal(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    scale: Pointer[Float64, MutUntrackedOrigin],
) -> Tuple[Int, Int]:
    """Osborne radix-2 balancing + isolation permutations (LAPACK ``DGEBAL``).
    """
    var ilo = 0
    var ihi = n - 1
    for i in range(n):
        scale.unsafe_store(i, 1.0)
    if n <= 1:
        return (0, n - 1)

    # Permute isolated eigenvalues to trailing rows/cols
    var changed = True
    while changed and ihi > ilo:
        changed = False
        for rev in range(ihi - ilo + 1):
            var r = ihi - rev
            var iso = True
            for c in range(ilo, ihi + 1):
                if c != r and a.unsafe_load(r * n + c) != 0.0:
                    iso = False
                    break
            if iso:
                scale.unsafe_store(ihi, Float64(r))
                if r != ihi:
                    for i in range(n):
                        var t = a.unsafe_load(i * n + r)
                        a.unsafe_store(i * n + r, a.unsafe_load(i * n + ihi))
                        a.unsafe_store(i * n + ihi, t)
                    for j in range(ilo, n):
                        var t = a.unsafe_load(r * n + j)
                        a.unsafe_store(r * n + j, a.unsafe_load(ihi * n + j))
                        a.unsafe_store(ihi * n + j, t)
                ihi -= 1
                changed = True
                break

    # Permute isolated eigenvalues to leading rows/cols
    changed = True
    while changed and ilo < ihi:
        changed = False
        for c in range(ilo, ihi + 1):
            var iso = True
            for r in range(ilo, ihi + 1):
                if r != c and a.unsafe_load(r * n + c) != 0.0:
                    iso = False
                    break
            if iso:
                scale.unsafe_store(ilo, Float64(c))
                if c != ilo:
                    for i in range(n):
                        var t = a.unsafe_load(i * n + c)
                        a.unsafe_store(i * n + c, a.unsafe_load(i * n + ilo))
                        a.unsafe_store(i * n + ilo, t)
                    for j in range(ilo, n):
                        var t = a.unsafe_load(c * n + j)
                        a.unsafe_store(c * n + j, a.unsafe_load(ilo * n + j))
                        a.unsafe_store(ilo * n + j, t)
                ilo += 1
                changed = True
                break

    # Osborne diagonal scaling by exact powers of 2
    var noconv = True
    var sweeps = 0
    while noconv and sweeps < 40:
        noconv = False
        sweeps += 1
        for i in range(ilo, ihi + 1):
            var c_norm = 0.0
            var r_norm = 0.0
            for j in range(ilo, ihi + 1):
                if j != i:
                    c_norm += abs(a.unsafe_load(j * n + i))
                    r_norm += abs(a.unsafe_load(i * n + j))
            if c_norm == 0.0 or r_norm == 0.0:
                continue
            var g = r_norm / 2.0
            var f = 1.0
            var s = c_norm + r_norm
            while c_norm < g:
                f *= 2.0
                c_norm *= 4.0
            g = r_norm * 2.0
            while c_norm > g:
                f *= 0.5
                c_norm *= 0.25
            if (c_norm + r_norm) / f < 0.95 * s:
                noconv = True
                var inv_f = 1.0 / f
                scale.unsafe_store(i, scale.unsafe_load(i) * f)
                for j in range(ilo, n):
                    a.unsafe_store(i * n + j, a.unsafe_load(i * n + j) * inv_f)
                for j in range(ihi + 1):
                    a.unsafe_store(j * n + i, a.unsafe_load(j * n + i) * f)
    return (ilo, ihi)


def _dgehrd(
    n: Int,
    ilo: Int,
    ihi: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    tau: Pointer[Float64, MutUntrackedOrigin],
):
    """Reduce ``A[ilo..ihi, ilo..ihi]`` to upper Hessenberg form ``H = Q^T * A * Q``.
    """
    for i in range(n):
        tau.unsafe_store(i, 0.0)
    if ihi - ilo <= 1:
        return
    var work = ScratchBuf[DType.float64](n)
    var vbuf = ScratchBuf[DType.float64](n)
    var vp = vbuf.ptr
    for i in range(ilo, ihi - 1):
        var rem = ihi - i
        # Copy column slice contiguously so larfg and right-update have unit stride
        var alpha = a.unsafe_load((i + 1) * n + i)
        for k in range(1, rem):
            vp.unsafe_store(k - 1, a.unsafe_load((i + 1 + k) * n + i))
        var res = larfg_real[DType.float64](rem, alpha, vp, 1)
        var beta = res[0]
        var t = res[1]
        tau.unsafe_store(i, t)
        for k in range(1, rem):
            a.unsafe_store((i + 1 + k) * n + i, vp.unsafe_load(k - 1))
        if t != 0.0:
            # Build contiguous v = [1, vp[0..rem-1]] in work_v (reuse vp shifted up by 1)
            for rev in range(rem - 1):
                var idx = rem - 1 - rev
                vp.unsafe_store(idx, vp.unsafe_load(idx - 1))
            vp.unsafe_store(0, 1.0)
            a.unsafe_store((i + 1) * n + i, 1.0)
            # Apply H from the right to A[0..ihi+1, i+1..ihi+1]: A -= (A * v) * (t * v^T)
            # Both row and vp are unit-stride -> 4-wide AVX2 FMA dot + axpy!
            for r in range(ihi + 1):
                var row = a.unsafe_offset(r * n + i + 1)
                var acc = SIMD[DType.float64, 4](0.0)
                var k = 0
                while k + 4 <= rem:
                    acc = row.unsafe_load[width=4](k).fma(
                        vp.unsafe_load[width=4](k), acc
                    )
                    k += 4
                var s = acc.reduce_add()
                while k < rem:
                    s += row.unsafe_load(k) * vp.unsafe_load(k)
                    k += 1
                var neg_ts = -t * s
                if neg_ts != 0.0:
                    axpy_real[DType.float64](rem, neg_ts, vp, row)
            # Apply H from the left to A[i+1..ihi+1, i+1..n]: A -= t * v * (v^T * A)
            var ncols = n - i - 1
            for c in range(ncols):
                work.ptr.unsafe_store(c, a.unsafe_load((i + 1) * n + i + 1 + c))
            for k in range(1, rem):
                var vk = vp.unsafe_load(k)
                if vk != 0.0:
                    axpy_real[DType.float64](
                        ncols,
                        vk,
                        a.unsafe_offset((i + 1 + k) * n + i + 1),
                        work.ptr,
                    )
            axpy_real[DType.float64](
                ncols, -t, work.ptr, a.unsafe_offset((i + 1) * n + i + 1)
            )
            for k in range(1, rem):
                var mult = -t * vp.unsafe_load(k)
                if mult != 0.0:
                    axpy_real[DType.float64](
                        ncols,
                        mult,
                        work.ptr,
                        a.unsafe_offset((i + 1 + k) * n + i + 1),
                    )
        a.unsafe_store((i + 1) * n + i, beta)
    _ = vbuf.count
    _ = work.count


def _dlanv2(
    a_in: Float64, b_in: Float64, c_in: Float64, d_in: Float64
) -> Tuple[
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
]:
    """Standardize a 2x2 real block into canonical Schur form (LAPACK ``DLANV2``).

    Returns ``(a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn)``.
    """
    var a = a_in
    var b = b_in
    var c = c_in
    var d = d_in
    var cs = 1.0
    var sn = 0.0
    var already_std = False
    if c == 0.0:
        already_std = True
    elif b == 0.0:
        cs = 0.0
        sn = 1.0
        var tmp = d
        d = a
        a = tmp
        b = -c
        c = 0.0
        already_std = True
    elif (a - d) == 0.0 and ((b > 0.0 and c < 0.0) or (b < 0.0 and c > 0.0)):
        already_std = True
    if not already_std:
        var tmp = a - d
        var p = 0.5 * tmp
        var bcmax = abs(b) if abs(b) >= abs(c) else abs(c)
        var bcmis = (
            (abs(c) if abs(b) >= abs(c) else abs(b))
            * (1.0 if b >= 0.0 else -1.0)
            * (1.0 if c >= 0.0 else -1.0)
        )
        var scale = abs(p) if abs(p) >= bcmax else bcmax
        var z = (p / scale) * p + (bcmax / scale) * bcmis
        if z >= 4.0 * EPS_F64:
            # Real eigenvalues
            z = p + libm_copysign(sqrt(scale) * sqrt(z), p)
            a = d + z
            d = d - (bcmax / z) * bcmis
            var tau = dlapy2(c, z)
            cs = z / tau
            sn = c / tau
            b = b - c
            c = 0.0
        else:
            # Complex conjugate or nearly equal real eigenvalues
            var sigma = b + c
            var tau = dlapy2(sigma, tmp)
            if tau > 0.0:
                cs = sqrt(0.5 * (1.0 + abs(sigma) / tau))
                sn = -(p / (tau * cs)) * (1.0 if sigma >= 0.0 else -1.0)
            var aa = a * cs + b * sn
            var bb = -a * sn + b * cs
            var cc = c * cs + d * sn
            var dd = -c * sn + d * cs
            a = aa * cs + cc * sn
            b = bb * cs + dd * sn
            c = -aa * sn + cc * cs
            d = -bb * sn + dd * cs
            tmp = 0.5 * (a + d)
            a = tmp
            d = tmp
            if c != 0.0:
                if b != 0.0:
                    if (b >= 0.0) == (c >= 0.0):
                        # Real eigenvalues!
                        var sab = sqrt(abs(b))
                        var sac = sqrt(abs(c))
                        p = libm_copysign(sab * sac, c)
                        tau = 1.0 / sqrt(abs(b + c))
                        a = tmp + p
                        d = tmp - p
                        b = b - c
                        c = 0.0
                        var cs1 = sab * tau
                        var sn1 = sac * tau
                        var cs_new = cs * cs1 - sn * sn1
                        var sn_new = cs * sn1 + sn * cs1
                        cs = cs_new
                        sn = sn_new
                else:
                    b = -c
                    c = 0.0
                    var tmp_c = cs
                    cs = -sn
                    sn = tmp_c
    var rt1r = a
    var rt2r = d
    var rt1i = 0.0
    var rt2i = 0.0
    if c != 0.0:
        rt1i = sqrt(abs(b)) * sqrt(abs(c))
        rt2i = -rt1i
    return (a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn)


def _dhseqr(
    n: Int,
    ilo: Int,
    ihi: Int,
    h_in: Pointer[Float64, MutUntrackedOrigin],
    wr: Pointer[Float64, MutUntrackedOrigin],
    wi: Pointer[Float64, MutUntrackedOrigin],
    compute_z: Bool,
    z: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Francis implicit double-shift QR iteration to real Schur form (LAPACK ``DLAHQR``).

    Uses power-of-2-padded row stride ``ldh`` for ``H`` to eliminate L1d/L2
    set-associativity conflict misses, and stores ``Z^T`` row-major so every
    right-update on Schur vectors runs as contiguous 4-wide AVX2 FMA sweeps.
    """
    var ldh = n + (5 if (n & 63) == 0 and n >= 64 else 0)
    var h_buf = ScratchBuf[DType.float64](n * ldh)
    var h = h_buf.ptr
    for r in range(n):
        var src = h_in.unsafe_offset(r * n)
        var dst = h.unsafe_offset(r * ldh)
        for c in range(n):
            dst.unsafe_store(c, src.unsafe_load(c))
    var zt_buf = ScratchBuf[DType.float64](n * n if compute_z else 1)
    var zt = zt_buf.ptr
    if compute_z:
        for r in range(n):
            for c in range(n):
                zt.unsafe_store(c * n + r, z.unsafe_load(r * n + c))

    # Record isolated eigenvalues outside [ilo..ihi]
    for i in range(ilo):
        wr.unsafe_store(i, h.unsafe_load(i * ldh + i))
        wi.unsafe_store(i, 0.0)
    for i in range(ihi + 1, n):
        wr.unsafe_store(i, h.unsafe_load(i * ldh + i))
        wi.unsafe_store(i, 0.0)
    # Zero strict lower Hessenberg entries
    for i in range(ilo + 2, ihi + 1):
        for j in range(ilo, i - 1):
            h.unsafe_store(i * ldh + j, 0.0)

    var max_its = 30 * (n if n > 10 else 10)
    var total_its = 0
    var i = ihi
    while i >= ilo:
        var its = 0
        var converged = False
        while its <= 40:
            # Find deflation index l in [ilo..i]
            var l = i
            while l > ilo:
                var tst = abs(h.unsafe_load((l - 1) * ldh + l - 1)) + abs(
                    h.unsafe_load(l * ldh + l)
                )
                if tst == 0.0:
                    tst = 1.0
                if abs(h.unsafe_load(l * ldh + l - 1)) <= EPS_F64 * tst:
                    h.unsafe_store(l * ldh + l - 1, 0.0)
                    break
                l -= 1
            if l == i:
                wr.unsafe_store(i, h.unsafe_load(i * ldh + i))
                wi.unsafe_store(i, 0.0)
                i -= 1
                converged = True
                break
            if l == i - 1:
                var lan = _dlanv2(
                    h.unsafe_load((i - 1) * ldh + i - 1),
                    h.unsafe_load((i - 1) * ldh + i),
                    h.unsafe_load(i * ldh + i - 1),
                    h.unsafe_load(i * ldh + i),
                )
                h.unsafe_store((i - 1) * ldh + i - 1, lan[0])
                h.unsafe_store((i - 1) * ldh + i, lan[1])
                h.unsafe_store(i * ldh + i - 1, lan[2])
                h.unsafe_store(i * ldh + i, lan[3])
                wr.unsafe_store(i - 1, lan[4])
                wi.unsafe_store(i - 1, lan[5])
                wr.unsafe_store(i, lan[6])
                wi.unsafe_store(i, lan[7])
                var cs = lan[8]
                var sn = lan[9]
                if sn != 0.0 or cs != 1.0:
                    for col in range(i + 1, n):
                        var x = h.unsafe_load((i - 1) * ldh + col)
                        var y = h.unsafe_load(i * ldh + col)
                        h.unsafe_store((i - 1) * ldh + col, cs * x + sn * y)
                        h.unsafe_store(i * ldh + col, -sn * x + cs * y)
                    for row in range(i - 1):
                        var x = h.unsafe_load(row * ldh + i - 1)
                        var y = h.unsafe_load(row * ldh + i)
                        h.unsafe_store(row * ldh + i - 1, cs * x + sn * y)
                        h.unsafe_store(row * ldh + i, -sn * x + cs * y)
                    if compute_z:
                        var zr0 = zt.unsafe_offset((i - 1) * n)
                        var zr1 = zt.unsafe_offset(i * n)
                        var vcs = SIMD[DType.float64, 4](cs)
                        var vsn = SIMD[DType.float64, 4](sn)
                        var vmsn = SIMD[DType.float64, 4](-sn)
                        var row = 0
                        while row + 4 <= n:
                            var x = zr0.unsafe_load[width=4](row)
                            var y = zr1.unsafe_load[width=4](row)
                            zr0.unsafe_store[width=4](row, vcs.fma(x, vsn * y))
                            zr1.unsafe_store[width=4](row, vmsn.fma(x, vcs * y))
                            row += 4
                        while row < n:
                            var x = zr0.unsafe_load(row)
                            var y = zr1.unsafe_load(row)
                            zr0.unsafe_store(row, cs * x + sn * y)
                            zr1.unsafe_store(row, -sn * x + cs * y)
                            row += 1
                i -= 2
                converged = True
                break

            if total_its >= max_its:
                raise_eig_nonconvergence()
            total_its += 1
            its += 1

            # Choose Francis double shift
            var h11 = h.unsafe_load((i - 1) * ldh + i - 1)
            var h22 = h.unsafe_load(i * ldh + i)
            var h12 = h.unsafe_load((i - 1) * ldh + i)
            var h21 = h.unsafe_load(i * ldh + i - 1)
            var s: Float64
            var p: Float64
            if its == 10 or its == 20 or its == 30:
                var ss = abs(h.unsafe_load(i * ldh + i - 1)) + abs(
                    h.unsafe_load((i - 1) * ldh + i - 2)
                )
                h11 = 0.75 * ss + h22
                h12 = -0.4375 * ss
                h21 = ss
                h22 = h11
                s = h11 + h22
                p = h11 * h22 - h12 * h21
            else:
                s = h11 + h22
                p = h11 * h22 - h12 * h21

            # Look for two consecutive small subdiagonals to start bulge chase
            var m = i - 2
            var v0 = 0.0
            var v1 = 0.0
            var v2 = 0.0
            while m >= l:
                var hmm = h.unsafe_load(m * ldh + m)
                var hm1m = h.unsafe_load((m + 1) * ldh + m)
                var hmm1 = h.unsafe_load(m * ldh + m + 1)
                var hm1m1 = h.unsafe_load((m + 1) * ldh + m + 1)
                var hm2m1 = h.unsafe_load((m + 2) * ldh + m + 1)
                v0 = (hmm * hmm - s * hmm + p) + hmm1 * hm1m
                v1 = hm1m * (hmm + hm1m1 - s)
                v2 = hm1m * hm2m1
                var vn = abs(v0) + abs(v1) + abs(v2)
                if vn != 0.0:
                    v0 /= vn
                    v1 /= vn
                    v2 /= vn
                if m == l:
                    break
                var hm_m1 = abs(h.unsafe_load(m * ldh + m - 1))
                var lhs = hm_m1 * (abs(v1) + abs(v2))
                var rhs = (
                    EPS_F64
                    * abs(v0)
                    * (
                        abs(h.unsafe_load((m - 1) * ldh + m - 1))
                        + abs(hmm)
                        + abs(hm1m1)
                    )
                )
                if lhs <= rhs:
                    break
                m -= 1

            # Chase 3x3 Householder bulge from m down to i-1
            for k in range(m, i):
                var nr = 3 if (i - k + 1) >= 3 else 2
                if k > m:
                    v0 = h.unsafe_load(k * ldh + k - 1)
                    v1 = h.unsafe_load((k + 1) * ldh + k - 1)
                    v2 = (
                        h.unsafe_load((k + 2) * ldh + k - 1) if nr == 3 else 0.0
                    )
                var scale_v = abs(v0) + abs(v1) + abs(v2)
                if scale_v == 0.0:
                    continue
                v0 /= scale_v
                v1 /= scale_v
                v2 /= scale_v
                var norm_v = dlapy3_local(v0, v1, v2)
                var beta = -libm_copysign(norm_v, v0)
                var t0 = (beta - v0) / beta
                var u1 = v1 / (v0 - beta)
                var u2 = (v2 / (v0 - beta)) if nr == 3 else 0.0
                var t1 = t0 * u1
                var t2 = t0 * u2
                if k > m:
                    h.unsafe_store(k * ldh + k - 1, beta * scale_v)
                    h.unsafe_store((k + 1) * ldh + k - 1, 0.0)
                    if nr == 3:
                        h.unsafe_store((k + 2) * ldh + k - 1, 0.0)
                elif m > l:
                    h.unsafe_store(
                        k * ldh + k - 1, -h.unsafe_load(k * ldh + k - 1)
                    )

                # Left update: H[k:k+nr, k:n] via 4-wide AVX2 FMA
                var r0 = h.unsafe_offset(k * ldh)
                var r1 = h.unsafe_offset((k + 1) * ldh)
                var vu1 = SIMD[DType.float64, 4](u1)
                var vt0 = SIMD[DType.float64, 4](-t0)
                var vt1 = SIMD[DType.float64, 4](-t1)
                if nr == 3:
                    var r2 = h.unsafe_offset((k + 2) * ldh)
                    var vu2 = SIMD[DType.float64, 4](u2)
                    var vt2 = SIMD[DType.float64, 4](-t2)
                    var col = k
                    while col + 4 <= n:
                        var x0 = r0.unsafe_load[width=4](col)
                        var x1 = r1.unsafe_load[width=4](col)
                        var x2 = r2.unsafe_load[width=4](col)
                        var sc = vu2.fma(x2, vu1.fma(x1, x0))
                        r0.unsafe_store[width=4](col, vt0.fma(sc, x0))
                        r1.unsafe_store[width=4](col, vt1.fma(sc, x1))
                        r2.unsafe_store[width=4](col, vt2.fma(sc, x2))
                        col += 4
                    while col < n:
                        var sum_c = (
                            r0.unsafe_load(col)
                            + u1 * r1.unsafe_load(col)
                            + u2 * r2.unsafe_load(col)
                        )
                        r0.unsafe_store(col, r0.unsafe_load(col) - t0 * sum_c)
                        r1.unsafe_store(col, r1.unsafe_load(col) - t1 * sum_c)
                        r2.unsafe_store(col, r2.unsafe_load(col) - t2 * sum_c)
                        col += 1
                else:
                    var col = k
                    while col + 4 <= n:
                        var x0 = r0.unsafe_load[width=4](col)
                        var x1 = r1.unsafe_load[width=4](col)
                        var sc = vu1.fma(x1, x0)
                        r0.unsafe_store[width=4](col, vt0.fma(sc, x0))
                        r1.unsafe_store[width=4](col, vt1.fma(sc, x1))
                        col += 4
                    while col < n:
                        var sum_c = r0.unsafe_load(col) + u1 * r1.unsafe_load(
                            col
                        )
                        r0.unsafe_store(col, r0.unsafe_load(col) - t0 * sum_c)
                        r1.unsafe_store(col, r1.unsafe_load(col) - t1 * sum_c)
                        col += 1

                # Right update: H[0:row_end, k:k+nr] (padded ldh breaks L1d aliasing)
                var row_end = (k + 4) if (k + 4) < (i + 1) else (i + 1)
                if nr == 3:
                    for row in range(row_end):
                        var hrow = h.unsafe_offset(row * ldh + k)
                        var h0 = hrow.unsafe_load(0)
                        var h1 = hrow.unsafe_load(1)
                        var h2 = hrow.unsafe_load(2)
                        var sum_r = h0 + u1 * h1 + u2 * h2
                        hrow.unsafe_store(0, h0 - t0 * sum_r)
                        hrow.unsafe_store(1, h1 - t1 * sum_r)
                        hrow.unsafe_store(2, h2 - t2 * sum_r)
                else:
                    for row in range(row_end):
                        var hrow = h.unsafe_offset(row * ldh + k)
                        var h0 = hrow.unsafe_load(0)
                        var h1 = hrow.unsafe_load(1)
                        var sum_r = h0 + u1 * h1
                        hrow.unsafe_store(0, h0 - t0 * sum_r)
                        hrow.unsafe_store(1, h1 - t1 * sum_r)

                if compute_z:
                    var z0 = zt.unsafe_offset(k * n)
                    var z1 = zt.unsafe_offset((k + 1) * n)
                    if nr == 3:
                        var z2 = zt.unsafe_offset((k + 2) * n)
                        var vu2 = SIMD[DType.float64, 4](u2)
                        var vt2 = SIMD[DType.float64, 4](-t2)
                        var row = 0
                        while row + 4 <= n:
                            var x0 = z0.unsafe_load[width=4](row)
                            var x1 = z1.unsafe_load[width=4](row)
                            var x2 = z2.unsafe_load[width=4](row)
                            var sz = vu2.fma(x2, vu1.fma(x1, x0))
                            z0.unsafe_store[width=4](row, vt0.fma(sz, x0))
                            z1.unsafe_store[width=4](row, vt1.fma(sz, x1))
                            z2.unsafe_store[width=4](row, vt2.fma(sz, x2))
                            row += 4
                        while row < n:
                            var x0 = z0.unsafe_load(row)
                            var x1 = z1.unsafe_load(row)
                            var x2 = z2.unsafe_load(row)
                            var sz = x0 + u1 * x1 + u2 * x2
                            z0.unsafe_store(row, x0 - t0 * sz)
                            z1.unsafe_store(row, x1 - t1 * sz)
                            z2.unsafe_store(row, x2 - t2 * sz)
                            row += 1
                    else:
                        var row = 0
                        while row + 4 <= n:
                            var x0 = z0.unsafe_load[width=4](row)
                            var x1 = z1.unsafe_load[width=4](row)
                            var sz = vu1.fma(x1, x0)
                            z0.unsafe_store[width=4](row, vt0.fma(sz, x0))
                            z1.unsafe_store[width=4](row, vt1.fma(sz, x1))
                            row += 4
                        while row < n:
                            var x0 = z0.unsafe_load(row)
                            var x1 = z1.unsafe_load(row)
                            var sz = x0 + u1 * x1
                            z0.unsafe_store(row, x0 - t0 * sz)
                            z1.unsafe_store(row, x1 - t1 * sz)
                            row += 1
        if not converged:
            raise_eig_nonconvergence()

    for r in range(n):
        var src = h.unsafe_offset(r * ldh)
        var dst = h_in.unsafe_offset(r * n)
        for c in range(n):
            dst.unsafe_store(c, src.unsafe_load(c))
    if compute_z:
        for r in range(n):
            for c in range(n):
                z.unsafe_store(r * n + c, zt.unsafe_load(c * n + r))
    _ = h_buf.count
    _ = zt_buf.count


@always_inline
def dlapy3_local(x: Float64, y: Float64, z: Float64) -> Float64:
    """Inline 3-argument hypot for Francis reflector."""
    var w = abs(x)
    if abs(y) > w:
        w = abs(y)
    if abs(z) > w:
        w = abs(z)
    if w == 0.0:
        return 0.0
    var rx = x / w
    var ry = y / w
    var rz = z / w
    return w * sqrt(rx * rx + ry * ry + rz * rz)


def _solve_2x2_real_shifted(
    a00: Float64,
    a01: Float64,
    a10: Float64,
    a11: Float64,
    lam: Float64,
    b0: Float64,
    b1: Float64,
    smin: Float64,
) -> Tuple[Float64, Float64]:
    """Solve 2x2 real linear system ``(A - lam*I) x = b`` with partial pivoting.
    """
    var d00 = a00 - lam
    var d11 = a11 - lam
    var det = d00 * d11 - a01 * a10
    if abs(det) < smin * smin:
        det = smin * smin if det >= 0.0 else -(smin * smin)
    var x0 = (d11 * b0 - a01 * b1) / det
    var x1 = (-a10 * b0 + d00 * b1) / det
    return (x0, x1)


def _solve_2x2_complex_shifted(
    a00: Float64,
    a01: Float64,
    a10: Float64,
    a11: Float64,
    wr: Float64,
    wi: Float64,
    b0r: Float64,
    b0i: Float64,
    b1r: Float64,
    b1i: Float64,
    smin: Float64,
) -> Tuple[Float64, Float64, Float64, Float64]:
    """Solve 2x2 complex shifted real block ``(A - (wr+i*wi)I) x = b``."""
    var d00r = a00 - wr
    var d00i = -wi
    var d11r = a11 - wr
    var d11i = -wi
    # det = d00 * d11 - a01 * a10
    var detr = (d00r * d11r - d00i * d11i) - a01 * a10
    var deti = d00r * d11i + d00i * d11r
    if dlapy2(detr, deti) < smin * smin:
        detr = smin * smin
        deti = 0.0
    var n0r = (d11r * b0r - d11i * b0i) - a01 * b1r
    var n0i = (d11r * b0i + d11i * b0r) - a01 * b1i
    var n1r = -a10 * b0r + (d00r * b1r - d00i * b1i)
    var n1i = -a10 * b0i + (d00r * b1i + d00i * b1r)
    var x0 = cdiv[DType.float64](n0r, n0i, detr, deti)
    var x1 = cdiv[DType.float64](n1r, n1i, detr, deti)
    return (x0[0], x0[1], x1[0], x1[1])


def _dtrevc_and_backtransform(
    n: Int,
    ilo: Int,
    ihi: Int,
    scale: Pointer[Float64, MutUntrackedOrigin],
    t: Pointer[Float64, MutUntrackedOrigin],
    z: Pointer[Float64, MutUntrackedOrigin],
    wr: Pointer[Float64, MutUntrackedOrigin],
    wi: Pointer[Float64, MutUntrackedOrigin],
    v_out: Pointer[Float64, MutUntrackedOrigin],
):
    """Compute normalized complex right eigenvectors from real Schur ``(T, Z)`` + ``DGEBAK``.
    """
    # Compute 1-norm of T for smin perturbation on defective blocks
    var tnorm: Float64 = 0.0
    for i in range(n):
        var rs: Float64 = 0.0
        for j in range(i if i > 0 else 0, n):
            rs += abs(t.unsafe_load(i * n + j))
        if i > 0:
            rs += abs(t.unsafe_load(i * n + i - 1))
        if rs > tnorm:
            tnorm = rs
    var eps_norm = EPS_F64 * (tnorm if tnorm > 1.0 else 1.0)

    # First compute eigenvectors X in Schur basis (stored as complex cols in v_out temporarily,
    # or real/imag buffers x_re, x_im of size n x n so we can multiply Z @ X via Level-3 GEMM!)
    var xr_buf = ScratchBuf[DType.float64](n * n, zero=True)
    var xi_buf = ScratchBuf[DType.float64](n * n, zero=True)
    var xr = xr_buf.ptr
    var xi = xi_buf.ptr

    var col = n - 1
    while col >= 0:
        if wi.unsafe_load(col) == 0.0:
            # Real eigenvector for column `col`
            var lam = wr.unsafe_load(col)
            var smin = EPS_F64 * abs(lam)
            if eps_norm > smin:
                smin = eps_norm
            if _SMLNUM > smin:
                smin = _SMLNUM
            xr.unsafe_store(col * n + col, 1.0)
            var k = col - 1
            while k >= 0:
                if k > 0 and t.unsafe_load(k * n + k - 1) != 0.0:
                    # 2x2 diagonal block at (k-1, k)
                    var b0: Float64 = 0.0
                    var b1: Float64 = 0.0
                    for j in range(k + 1, col + 1):
                        var xj = xr.unsafe_load(j * n + col)
                        b0 -= t.unsafe_load((k - 1) * n + j) * xj
                        b1 -= t.unsafe_load(k * n + j) * xj
                    var sol = _solve_2x2_real_shifted(
                        t.unsafe_load((k - 1) * n + k - 1),
                        t.unsafe_load((k - 1) * n + k),
                        t.unsafe_load(k * n + k - 1),
                        t.unsafe_load(k * n + k),
                        lam,
                        b0,
                        b1,
                        smin,
                    )
                    xr.unsafe_store((k - 1) * n + col, sol[0])
                    xr.unsafe_store(k * n + col, sol[1])
                    # Rescale if growing too large
                    var mx = abs(sol[0]) if abs(sol[0]) > abs(sol[1]) else abs(
                        sol[1]
                    )
                    if mx > 1e100:
                        var sf = 1.0 / mx
                        for r in range(k - 1, col + 1):
                            xr.unsafe_store(
                                r * n + col, xr.unsafe_load(r * n + col) * sf
                            )
                    k -= 2
                else:
                    var rhs: Float64 = 0.0
                    for j in range(k + 1, col + 1):
                        rhs -= t.unsafe_load(k * n + j) * xr.unsafe_load(
                            j * n + col
                        )
                    var diag = t.unsafe_load(k * n + k) - lam
                    if abs(diag) < smin:
                        diag = smin if diag >= 0.0 else -smin
                    var val = rhs / diag
                    xr.unsafe_store(k * n + col, val)
                    if abs(val) > 1e100:
                        var sf = 1.0 / abs(val)
                        for r in range(k, col + 1):
                            xr.unsafe_store(
                                r * n + col, xr.unsafe_load(r * n + col) * sf
                            )
                    k -= 1
            col -= 1
        else:
            # Complex conjugate pair at (col-1, col): lam = wr[col-1] + i*wi[col-1] (wi > 0)
            var c0 = col - 1
            var lr = wr.unsafe_load(c0)
            var li = wi.unsafe_load(c0)
            var smin = EPS_F64 * (abs(lr) + abs(li))
            if eps_norm > smin:
                smin = eps_norm
            if _SMLNUM > smin:
                smin = _SMLNUM
            # Solve 2x2 block for initial eigenvector components (c0, col)
            var t12 = t.unsafe_load(c0 * n + col)
            var t21 = t.unsafe_load(col * n + c0)
            if abs(t12) >= abs(t21):
                xr.unsafe_store(c0 * n + c0, li)
                xi.unsafe_store(c0 * n + c0, 0.0)
                xr.unsafe_store(col * n + c0, 0.0)
                xi.unsafe_store(col * n + c0, -t21)
                # Verify (T22 - lam*I) * [li; -i*t21] = [0; 0]:
                # row0: -i*li*li + t12*(-i*t21) = -i*(li^2 + t12*t21) = 0 (since li^2 = -t12*t21!)
                # wait: t12 * t21 < 0 so li^2 = -t12*t21 -> li^2 + t12*t21 = 0!
                # Actually check row0: (a - (a+i*li))*li + t12*(-i*t21) = -i*li^2 - i*t12*t21 = -i*(li^2 + t12*t21) = 0!
                # Wait: row0 has -i*li^2 - i*t12*t21 = 0 -> EXACT!
                # Check row1: t21*li + (-i*li)*(-i*t21) = t21*li - li*t21 = 0 -> EXACT!
            else:
                xr.unsafe_store(c0 * n + c0, 0.0)
                xi.unsafe_store(c0 * n + c0, -t12)
                xr.unsafe_store(col * n + c0, li)
                xi.unsafe_store(col * n + c0, 0.0)
            var k = c0 - 1
            while k >= 0:
                if k > 0 and t.unsafe_load(k * n + k - 1) != 0.0:
                    var b0r: Float64 = 0.0
                    var b0i: Float64 = 0.0
                    var b1r: Float64 = 0.0
                    var b1i: Float64 = 0.0
                    for j in range(k + 1, col + 1):
                        var xjr = xr.unsafe_load(j * n + c0)
                        var xji = xi.unsafe_load(j * n + c0)
                        var t0j = t.unsafe_load((k - 1) * n + j)
                        var t1j = t.unsafe_load(k * n + j)
                        b0r -= t0j * xjr
                        b0i -= t0j * xji
                        b1r -= t1j * xjr
                        b1i -= t1j * xji
                    var sol = _solve_2x2_complex_shifted(
                        t.unsafe_load((k - 1) * n + k - 1),
                        t.unsafe_load((k - 1) * n + k),
                        t.unsafe_load(k * n + k - 1),
                        t.unsafe_load(k * n + k),
                        lr,
                        li,
                        b0r,
                        b0i,
                        b1r,
                        b1i,
                        smin,
                    )
                    xr.unsafe_store((k - 1) * n + c0, sol[0])
                    xi.unsafe_store((k - 1) * n + c0, sol[1])
                    xr.unsafe_store(k * n + c0, sol[2])
                    xi.unsafe_store(k * n + c0, sol[3])
                    var mx = dlapy2(sol[0], sol[1])
                    var mx2 = dlapy2(sol[2], sol[3])
                    if mx2 > mx:
                        mx = mx2
                    if mx > 1e100:
                        var sf = 1.0 / mx
                        for r in range(k - 1, col + 1):
                            xr.unsafe_store(
                                r * n + c0, xr.unsafe_load(r * n + c0) * sf
                            )
                            xi.unsafe_store(
                                r * n + c0, xi.unsafe_load(r * n + c0) * sf
                            )
                    k -= 2
                else:
                    var br: Float64 = 0.0
                    var bi: Float64 = 0.0
                    for j in range(k + 1, col + 1):
                        var tkj = t.unsafe_load(k * n + j)
                        br -= tkj * xr.unsafe_load(j * n + c0)
                        bi -= tkj * xi.unsafe_load(j * n + c0)
                    var dr = t.unsafe_load(k * n + k) - lr
                    var di = -li
                    if dlapy2(dr, di) < smin:
                        dr = smin
                        di = 0.0
                    var q = cdiv[DType.float64](br, bi, dr, di)
                    xr.unsafe_store(k * n + c0, q[0])
                    xi.unsafe_store(k * n + c0, q[1])
                    var mag = dlapy2(q[0], q[1])
                    if mag > 1e100:
                        var sf = 1.0 / mag
                        for r in range(k, col + 1):
                            xr.unsafe_store(
                                r * n + c0, xr.unsafe_load(r * n + c0) * sf
                            )
                            xi.unsafe_store(
                                r * n + c0, xi.unsafe_load(r * n + c0) * sf
                            )
                    k -= 1
            # Copy conjugate into column `col`
            for r in range(col + 1):
                xr.unsafe_store(r * n + col, xr.unsafe_load(r * n + c0))
                xi.unsafe_store(r * n + col, -xi.unsafe_load(r * n + c0))
            col -= 2

    # Back-transform V_re = Z @ X_re, V_im = Z @ X_im via Level-3 GEMM!
    var vr_buf = ScratchBuf[DType.float64](n * n)
    var vi_buf = ScratchBuf[DType.float64](n * n)
    gemm_real[DType.float64](
        False, False, n, n, n, 1.0, z, n, xr, n, 0.0, vr_buf.ptr, n
    )
    gemm_real[DType.float64](
        False, False, n, n, n, 1.0, z, n, xi, n, 0.0, vi_buf.ptr, n
    )
    _ = xr_buf.count
    _ = xi_buf.count

    # DGEBAK: apply diagonal scaling on [ilo..ihi] and reverse permutations
    for i in range(ilo, ihi + 1):
        var s = scale.unsafe_load(i)
        if s != 1.0:
            scal_real[DType.float64](n, s, vr_buf.ptr.unsafe_offset(i * n))
            scal_real[DType.float64](n, s, vi_buf.ptr.unsafe_offset(i * n))
    # Undo leading isolation swaps (ilo-1 down to 0)
    for rev in range(ilo):
        var i = ilo - 1 - rev
        var k = Int(scale.unsafe_load(i))
        if k != i:
            for c in range(n):
                var tr = vr_buf.ptr.unsafe_load(i * n + c)
                var ti = vi_buf.ptr.unsafe_load(i * n + c)
                vr_buf.ptr.unsafe_store(
                    i * n + c, vr_buf.ptr.unsafe_load(k * n + c)
                )
                vi_buf.ptr.unsafe_store(
                    i * n + c, vi_buf.ptr.unsafe_load(k * n + c)
                )
                vr_buf.ptr.unsafe_store(k * n + c, tr)
                vi_buf.ptr.unsafe_store(k * n + c, ti)
    # Undo trailing isolation swaps (ihi+1 up to n-1)
    for i in range(ihi + 1, n):
        var k = Int(scale.unsafe_load(i))
        if k != i:
            for c in range(n):
                var tr = vr_buf.ptr.unsafe_load(i * n + c)
                var ti = vi_buf.ptr.unsafe_load(i * n + c)
                vr_buf.ptr.unsafe_store(
                    i * n + c, vr_buf.ptr.unsafe_load(k * n + c)
                )
                vi_buf.ptr.unsafe_store(
                    i * n + c, vi_buf.ptr.unsafe_load(k * n + c)
                )
                vr_buf.ptr.unsafe_store(k * n + c, tr)
                vi_buf.ptr.unsafe_store(k * n + c, ti)

    # Normalize each eigenvector column to unit Euclidean norm and interleave into v_out
    for c in range(n):
        var sc: Float64 = 0.0
        var ssq: Float64 = 1.0
        for r in range(n):
            var a1 = abs(vr_buf.ptr.unsafe_load(r * n + c))
            var a2 = abs(vi_buf.ptr.unsafe_load(r * n + c))
            if a1 != 0.0:
                if sc < a1:
                    var q = sc / a1
                    ssq = 1.0 + ssq * q * q
                    sc = a1
                else:
                    var q = a1 / sc
                    ssq += q * q
            if a2 != 0.0:
                if sc < a2:
                    var q = sc / a2
                    ssq = 1.0 + ssq * q * q
                    sc = a2
                else:
                    var q = a2 / sc
                    ssq += q * q
        var nrm = sc * sqrt(ssq)
        var inv_n = (1.0 / nrm) if nrm > 0.0 else 0.0
        for r in range(n):
            var idx = 2 * (r * n + c)
            v_out.unsafe_store(idx, vr_buf.ptr.unsafe_load(r * n + c) * inv_n)
            v_out.unsafe_store(
                idx + 1, vi_buf.ptr.unsafe_load(r * n + c) * inv_n
            )
    _ = vr_buf.count
    _ = vi_buf.count


def _eig_single_real(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    compute_v: Bool,
    w_cplx: Pointer[Float64, MutUntrackedOrigin],
    v_cplx: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Solve one ``n x n`` general real eigenproblem returning complex128 ``(w, v)``.
    """
    if n <= 0:
        return
    if n == 1:
        w_cplx.unsafe_store(0, a.unsafe_load(0))
        w_cplx.unsafe_store(1, 0.0)
        if compute_v:
            v_cplx.unsafe_store(0, 1.0)
            v_cplx.unsafe_store(1, 0.0)
        return

    var scale = ScratchBuf[DType.float64](n)
    var bal = _dgebal(n, a, scale.ptr)
    var ilo = bal[0]
    var ihi = bal[1]

    var tau = ScratchBuf[DType.float64](n)
    _dgehrd(n, ilo, ihi, a, tau.ptr)

    var z = ScratchBuf[DType.float64](n * n if compute_v else 1)
    if compute_v:
        for i in range(n):
            for j in range(n):
                z.ptr.unsafe_store(i * n + j, 1.0 if i == j else 0.0)
        var nh = ihi - ilo
        if nh > 1:
            ormqr_left_real[DType.float64](
                False,
                nh,
                nh,
                nh - 1,
                a.unsafe_offset((ilo + 1) * n + ilo),
                n,
                tau.ptr.unsafe_offset(ilo),
                z.ptr.unsafe_offset((ilo + 1) * n + ilo + 1),
                n,
            )

    var wr = ScratchBuf[DType.float64](n)
    var wi = ScratchBuf[DType.float64](n)
    _dhseqr(n, ilo, ihi, a, wr.ptr, wi.ptr, compute_v, z.ptr)
    for i in range(n):
        w_cplx.unsafe_store(2 * i, wr.ptr.unsafe_load(i))
        w_cplx.unsafe_store(2 * i + 1, wi.ptr.unsafe_load(i))
    if compute_v:
        _dtrevc_and_backtransform(
            n, ilo, ihi, scale.ptr, a, z.ptr, wr.ptr, wi.ptr, v_cplx
        )
    _ = scale.count
    _ = tau.count
    _ = z.count
    _ = wr.count
    _ = wi.count


# ---------------------------------------------------------------------------
# General Complex Nonsymmetric Eigensolver (ZGEBAL -> ZGEHRD -> ZHSEQR -> ZTREVC -> ZGEBAK)
# ---------------------------------------------------------------------------


def _zgebal(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    scale: Pointer[Float64, MutUntrackedOrigin],
) -> Tuple[Int, Int]:
    """Complex Osborne radix-2 balancing + isolation permutations (LAPACK ``ZGEBAL``).
    """
    var ilo = 0
    var ihi = n - 1
    for i in range(n):
        scale.unsafe_store(i, 1.0)
    if n <= 1:
        return (0, n - 1)

    var changed = True
    while changed and ihi > ilo:
        changed = False
        for rev in range(ihi - ilo + 1):
            var r = ihi - rev
            var iso = True
            for c in range(ilo, ihi + 1):
                if c != r:
                    var idx = 2 * (r * n + c)
                    if (
                        a.unsafe_load(idx) != 0.0
                        or a.unsafe_load(idx + 1) != 0.0
                    ):
                        iso = False
                        break
            if iso:
                scale.unsafe_store(ihi, Float64(r))
                if r != ihi:
                    for i in range(n):
                        var i1 = 2 * (i * n + r)
                        var i2 = 2 * (i * n + ihi)
                        var tr = a.unsafe_load(i1)
                        var ti = a.unsafe_load(i1 + 1)
                        a.unsafe_store(i1, a.unsafe_load(i2))
                        a.unsafe_store(i1 + 1, a.unsafe_load(i2 + 1))
                        a.unsafe_store(i2, tr)
                        a.unsafe_store(i2 + 1, ti)
                    for j in range(ilo, n):
                        var i1 = 2 * (r * n + j)
                        var i2 = 2 * (ihi * n + j)
                        var tr = a.unsafe_load(i1)
                        var ti = a.unsafe_load(i1 + 1)
                        a.unsafe_store(i1, a.unsafe_load(i2))
                        a.unsafe_store(i1 + 1, a.unsafe_load(i2 + 1))
                        a.unsafe_store(i2, tr)
                        a.unsafe_store(i2 + 1, ti)
                ihi -= 1
                changed = True
                break

    changed = True
    while changed and ilo < ihi:
        changed = False
        for c in range(ilo, ihi + 1):
            var iso = True
            for r in range(ilo, ihi + 1):
                if r != c:
                    var idx = 2 * (r * n + c)
                    if (
                        a.unsafe_load(idx) != 0.0
                        or a.unsafe_load(idx + 1) != 0.0
                    ):
                        iso = False
                        break
            if iso:
                scale.unsafe_store(ilo, Float64(c))
                if c != ilo:
                    for i in range(n):
                        var i1 = 2 * (i * n + c)
                        var i2 = 2 * (i * n + ilo)
                        var tr = a.unsafe_load(i1)
                        var ti = a.unsafe_load(i1 + 1)
                        a.unsafe_store(i1, a.unsafe_load(i2))
                        a.unsafe_store(i1 + 1, a.unsafe_load(i2 + 1))
                        a.unsafe_store(i2, tr)
                        a.unsafe_store(i2 + 1, ti)
                    for j in range(ilo, n):
                        var i1 = 2 * (c * n + j)
                        var i2 = 2 * (ilo * n + j)
                        var tr = a.unsafe_load(i1)
                        var ti = a.unsafe_load(i1 + 1)
                        a.unsafe_store(i1, a.unsafe_load(i2))
                        a.unsafe_store(i1 + 1, a.unsafe_load(i2 + 1))
                        a.unsafe_store(i2, tr)
                        a.unsafe_store(i2 + 1, ti)
                ilo += 1
                changed = True
                break

    var noconv = True
    var sweeps = 0
    while noconv and sweeps < 40:
        noconv = False
        sweeps += 1
        for i in range(ilo, ihi + 1):
            var c_norm = 0.0
            var r_norm = 0.0
            for j in range(ilo, ihi + 1):
                if j != i:
                    var ci = 2 * (j * n + i)
                    var ri = 2 * (i * n + j)
                    c_norm += abs(a.unsafe_load(ci)) + abs(
                        a.unsafe_load(ci + 1)
                    )
                    r_norm += abs(a.unsafe_load(ri)) + abs(
                        a.unsafe_load(ri + 1)
                    )
            if c_norm == 0.0 or r_norm == 0.0:
                continue
            var g = r_norm / 2.0
            var f = 1.0
            var s = c_norm + r_norm
            while c_norm < g:
                f *= 2.0
                c_norm *= 4.0
            g = r_norm * 2.0
            while c_norm > g:
                f *= 0.5
                c_norm *= 0.25
            if (c_norm + r_norm) / f < 0.95 * s:
                noconv = True
                var inv_f = 1.0 / f
                scale.unsafe_store(i, scale.unsafe_load(i) * f)
                for j in range(ilo, n):
                    var ri = 2 * (i * n + j)
                    a.unsafe_store(ri, a.unsafe_load(ri) * inv_f)
                    a.unsafe_store(ri + 1, a.unsafe_load(ri + 1) * inv_f)
                for j in range(ihi + 1):
                    var ci = 2 * (j * n + i)
                    a.unsafe_store(ci, a.unsafe_load(ci) * f)
                    a.unsafe_store(ci + 1, a.unsafe_load(ci + 1) * f)
    return (ilo, ihi)


def _zgehrd(
    n: Int,
    ilo: Int,
    ihi: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    tau: Pointer[Float64, MutUntrackedOrigin],
):
    """Reduce complex ``A[ilo..ihi, ilo..ihi]`` to upper Hessenberg ``H = Q^H * A * Q``.
    """
    for i in range(2 * n):
        tau.unsafe_store(i, 0.0)
    if ihi - ilo <= 1:
        return
    var work = ScratchBuf[DType.float64](2 * n)
    for i in range(ilo, ihi - 1):
        var rem = ihi - i
        var eidx = 2 * ((i + 1) * n + i)
        var res = larfg_complex[DType.float64](
            rem,
            a.unsafe_load(eidx),
            a.unsafe_load(eidx + 1),
            a.unsafe_offset(2 * ((i + 2) * n + i)) if rem > 1 else a,
            n,
        )
        var beta = res[0]
        var tr = res[1]
        var ti = res[2]
        tau.unsafe_store(2 * i, tr)
        tau.unsafe_store(2 * i + 1, ti)
        if tr != 0.0 or ti != 0.0:
            a.unsafe_store(eidx, 1.0)
            a.unsafe_store(eidx + 1, 0.0)
            # Apply H = I - tau * v * v^H from the right to A[0..ihi+1, i+1..ihi+1]:
            # A -= (A * v) * (tau * v^H)
            for r in range(ihi + 1):
                var sr = 0.0
                var si = 0.0
                var row = a.unsafe_offset(2 * (r * n + i + 1))
                for k in range(rem):
                    var ar = row.unsafe_load(2 * k)
                    var ai = row.unsafe_load(2 * k + 1)
                    var vidx = 2 * ((i + 1 + k) * n + i)
                    var vr = a.unsafe_load(vidx)
                    var vi = a.unsafe_load(vidx + 1)
                    sr += ar * vr - ai * vi
                    si += ar * vi + ai * vr
                var tsr = tr * sr - ti * si
                var tsi = tr * si + ti * sr
                if tsr != 0.0 or tsi != 0.0:
                    for k in range(rem):
                        var vidx = 2 * ((i + 1 + k) * n + i)
                        var vr = a.unsafe_load(vidx)
                        var vi = -a.unsafe_load(vidx + 1)  # conj(v[k])
                        row.unsafe_store(
                            2 * k,
                            row.unsafe_load(2 * k) - (tsr * vr - tsi * vi),
                        )
                        row.unsafe_store(
                            2 * k + 1,
                            row.unsafe_load(2 * k + 1) - (tsr * vi + tsi * vr),
                        )
            # Apply H^H = I - conj(tau) * v * v^H from the left to A[i+1..ihi+1, i+1..n]
            var ncols = n - i - 1
            for c in range(ncols):
                var cidx = 2 * ((i + 1) * n + i + 1 + c)
                work.ptr.unsafe_store(2 * c, a.unsafe_load(cidx))
                work.ptr.unsafe_store(2 * c + 1, a.unsafe_load(cidx + 1))
            for k in range(1, rem):
                var vidx = 2 * ((i + 1 + k) * n + i)
                var vr = a.unsafe_load(vidx)
                var vi = -a.unsafe_load(vidx + 1)  # conj(v[k])
                if vr != 0.0 or vi != 0.0:
                    axpy_complex[DType.float64](
                        ncols,
                        vr,
                        vi,
                        a.unsafe_offset(2 * ((i + 1 + k) * n + i + 1)),
                        work.ptr,
                    )
            var ctr = -tr
            var cti = ti  # -conj(tau)
            axpy_complex[DType.float64](
                ncols,
                ctr,
                cti,
                work.ptr,
                a.unsafe_offset(2 * ((i + 1) * n + i + 1)),
            )
            for k in range(1, rem):
                var vidx = 2 * ((i + 1 + k) * n + i)
                var vr = a.unsafe_load(vidx)
                var vi = a.unsafe_load(vidx + 1)
                var mr = ctr * vr - cti * vi
                var mi = ctr * vi + cti * vr
                if mr != 0.0 or mi != 0.0:
                    axpy_complex[DType.float64](
                        ncols,
                        mr,
                        mi,
                        work.ptr,
                        a.unsafe_offset(2 * ((i + 1 + k) * n + i + 1)),
                    )
        a.unsafe_store(eidx, beta)
        a.unsafe_store(eidx + 1, 0.0)
    _ = work.count


def _zhseqr(
    n: Int,
    ilo: Int,
    ihi: Int,
    h: Pointer[Float64, MutUntrackedOrigin],
    w: Pointer[Float64, MutUntrackedOrigin],
    compute_z: Bool,
    z: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Complex implicit shifted QR iteration to upper-triangular Schur form (LAPACK ``ZLAHQR``).
    """
    for i in range(ilo):
        w.unsafe_store(2 * i, h.unsafe_load(2 * (i * n + i)))
        w.unsafe_store(2 * i + 1, h.unsafe_load(2 * (i * n + i) + 1))
    for i in range(ihi + 1, n):
        w.unsafe_store(2 * i, h.unsafe_load(2 * (i * n + i)))
        w.unsafe_store(2 * i + 1, h.unsafe_load(2 * (i * n + i) + 1))
    for i in range(ilo + 2, ihi + 1):
        for j in range(ilo, i - 1):
            h.unsafe_store(2 * (i * n + j), 0.0)
            h.unsafe_store(2 * (i * n + j) + 1, 0.0)

    var max_its = 30 * (n if n > 10 else 10)
    var total_its = 0
    var i = ihi
    while i >= ilo:
        var its = 0
        var converged = False
        while its <= 40:
            var l = i
            while l > ilo:
                var d1 = 2 * ((l - 1) * n + l - 1)
                var d2 = 2 * (l * n + l)
                var sub = 2 * (l * n + l - 1)
                var tst = (
                    abs(h.unsafe_load(d1))
                    + abs(h.unsafe_load(d1 + 1))
                    + abs(h.unsafe_load(d2))
                    + abs(h.unsafe_load(d2 + 1))
                )
                if tst == 0.0:
                    tst = 1.0
                if (
                    abs(h.unsafe_load(sub)) + abs(h.unsafe_load(sub + 1))
                    <= EPS_F64 * tst
                ):
                    h.unsafe_store(sub, 0.0)
                    h.unsafe_store(sub + 1, 0.0)
                    break
                l -= 1
            if l == i:
                w.unsafe_store(2 * i, h.unsafe_load(2 * (i * n + i)))
                w.unsafe_store(2 * i + 1, h.unsafe_load(2 * (i * n + i) + 1))
                i -= 1
                converged = True
                break
            if total_its >= max_its:
                raise_eig_nonconvergence()
            total_its += 1
            its += 1

            # Complex Wilkinson shift from trailing 2x2
            var i11 = 2 * ((i - 1) * n + i - 1)
            var i22 = 2 * (i * n + i)
            var i12 = 2 * ((i - 1) * n + i)
            var i21 = 2 * (i * n + i - 1)
            var sr: Float64
            var si: Float64
            if its == 10 or its == 20 or its == 30:
                var ss = 0.75 * (
                    abs(h.unsafe_load(i21)) + abs(h.unsafe_load(i21 + 1))
                )
                sr = h.unsafe_load(i22) + ss
                si = h.unsafe_load(i22 + 1) + 0.5 * ss
            else:
                var a11r = h.unsafe_load(i11)
                var a11i = h.unsafe_load(i11 + 1)
                var a22r = h.unsafe_load(i22)
                var a22i = h.unsafe_load(i22 + 1)
                var a12r = h.unsafe_load(i12)
                var a12i = h.unsafe_load(i12 + 1)
                var a21r = h.unsafe_load(i21)
                var a21i = h.unsafe_load(i21 + 1)
                var tr_r = 0.5 * (a11r - a22r)
                var tr_i = 0.5 * (a11i - a22i)
                # disc = tr^2 + a12 * a21
                var dr = (tr_r * tr_r - tr_i * tr_i) + (
                    a12r * a21r - a12i * a21i
                )
                var di = 2.0 * tr_r * tr_i + (a12r * a21i + a12i * a21r)
                var sq = csqrt_f64(dr, di)
                var u1r = tr_r + sq[0]
                var u1i = tr_i + sq[1]
                var u2r = tr_r - sq[0]
                var u2i = tr_i - sq[1]
                # Eigenvalues are a22 + u1 and a22 + u2; choose closer to a22 (smaller |u|)
                if dlapy2(u1r, u1i) <= dlapy2(u2r, u2i):
                    sr = a22r + u1r
                    si = a22i + u1i
                else:
                    sr = a22r + u2r
                    si = a22i + u2i

            # Single-shift bulge chase using 2x2 complex Householder reflectors
            var v_arr = ScratchBuf[DType.float64](4)
            for k in range(l, i):
                var v0r: Float64
                var v0i: Float64
                var v1r: Float64
                var v1i: Float64
                if k == l:
                    var kl = 2 * (l * n + l)
                    var kl1 = 2 * ((l + 1) * n + l)
                    v0r = h.unsafe_load(kl) - sr
                    v0i = h.unsafe_load(kl + 1) - si
                    v1r = h.unsafe_load(kl1)
                    v1i = h.unsafe_load(kl1 + 1)
                else:
                    var k0 = 2 * (k * n + k - 1)
                    var k1 = 2 * ((k + 1) * n + k - 1)
                    v0r = h.unsafe_load(k0)
                    v0i = h.unsafe_load(k0 + 1)
                    v1r = h.unsafe_load(k1)
                    v1i = h.unsafe_load(k1 + 1)
                v_arr.ptr.unsafe_store(0, v1r)
                v_arr.ptr.unsafe_store(1, v1i)
                var res = larfg_complex[DType.float64](
                    2, v0r, v0i, v_arr.ptr, 1
                )
                var beta = res[0]
                var tr = res[1]
                var ti = res[2]
                if tr == 0.0 and ti == 0.0:
                    continue
                var u1r = v_arr.ptr.unsafe_load(0)
                var u1i = v_arr.ptr.unsafe_load(1)
                if k > l:
                    h.unsafe_store(2 * (k * n + k - 1), beta)
                    h.unsafe_store(2 * (k * n + k - 1) + 1, 0.0)
                    h.unsafe_store(2 * ((k + 1) * n + k - 1), 0.0)
                    h.unsafe_store(2 * ((k + 1) * n + k - 1) + 1, 0.0)

                # Left apply H^H = I - conj(tau) * [1; u1] * [1, conj(u1)] to rows k, k+1 cols k..n
                var ctr = tr
                var cti = -ti  # conj(tau)
                for col in range(k, n):
                    var c0 = 2 * (k * n + col)
                    var c1 = 2 * ((k + 1) * n + col)
                    var x0r = h.unsafe_load(c0)
                    var x0i = h.unsafe_load(c0 + 1)
                    var x1r = h.unsafe_load(c1)
                    var x1i = h.unsafe_load(c1 + 1)
                    # s = x0 + conj(u1) * x1
                    var dot_r = x0r + (u1r * x1r + u1i * x1i)
                    var dot_i = x0i + (u1r * x1i - u1i * x1r)
                    # w = conj(tau) * s
                    var wr = ctr * dot_r - cti * dot_i
                    var wi = ctr * dot_i + cti * dot_r
                    h.unsafe_store(c0, x0r - wr)
                    h.unsafe_store(c0 + 1, x0i - wi)
                    h.unsafe_store(c1, x1r - (u1r * wr - u1i * wi))
                    h.unsafe_store(c1 + 1, x1i - (u1r * wi + u1i * wr))

                # Right apply H = I - tau * [1; u1] * [1, conj(u1)] to cols k, k+1 rows 0..row_end
                var row_end = (k + 3) if (k + 3) < (i + 1) else (i + 1)
                for row in range(row_end):
                    var c0 = 2 * (row * n + k)
                    var c1 = 2 * (row * n + k + 1)
                    var x0r = h.unsafe_load(c0)
                    var x0i = h.unsafe_load(c0 + 1)
                    var x1r = h.unsafe_load(c1)
                    var x1i = h.unsafe_load(c1 + 1)
                    # s = x0 + x1 * u1
                    var dot_r = x0r + (x1r * u1r - x1i * u1i)
                    var dot_i = x0i + (x1r * u1i + x1i * u1r)
                    var wr = tr * dot_r - ti * dot_i
                    var wi = tr * dot_i + ti * dot_r
                    h.unsafe_store(c0, x0r - wr)
                    h.unsafe_store(c0 + 1, x0i - wi)
                    # x1 -= w * conj(u1)
                    h.unsafe_store(c1, x1r - (wr * u1r + wi * u1i))
                    h.unsafe_store(c1 + 1, x1i - (wi * u1r - wr * u1i))

                if compute_z:
                    for row in range(n):
                        var c0 = 2 * (row * n + k)
                        var c1 = 2 * (row * n + k + 1)
                        var x0r = z.unsafe_load(c0)
                        var x0i = z.unsafe_load(c0 + 1)
                        var x1r = z.unsafe_load(c1)
                        var x1i = z.unsafe_load(c1 + 1)
                        var dot_r = x0r + (x1r * u1r - x1i * u1i)
                        var dot_i = x0i + (x1r * u1i + x1i * u1r)
                        var wr = tr * dot_r - ti * dot_i
                        var wi = tr * dot_i + ti * dot_r
                        z.unsafe_store(c0, x0r - wr)
                        z.unsafe_store(c0 + 1, x0i - wi)
                        z.unsafe_store(c1, x1r - (wr * u1r + wi * u1i))
                        z.unsafe_store(c1 + 1, x1i - (wi * u1r - wr * u1i))
            _ = v_arr.count
        if not converged:
            raise_eig_nonconvergence()


def _ztrevc_and_backtransform(
    n: Int,
    ilo: Int,
    ihi: Int,
    scale: Pointer[Float64, MutUntrackedOrigin],
    t: Pointer[Float64, MutUntrackedOrigin],
    z: Pointer[Float64, MutUntrackedOrigin],
    w: Pointer[Float64, MutUntrackedOrigin],
    v_out: Pointer[Float64, MutUntrackedOrigin],
):
    """Compute normalized right eigenvectors of complex upper-triangular Schur ``(T, Z)`` + ``ZGEBAK``.
    """
    var tnorm: Float64 = 0.0
    for i in range(n):
        var rs: Float64 = 0.0
        for j in range(i, n):
            var idx = 2 * (i * n + j)
            rs += abs(t.unsafe_load(idx)) + abs(t.unsafe_load(idx + 1))
        if rs > tnorm:
            tnorm = rs
    var eps_norm = EPS_F64 * (tnorm if tnorm > 1.0 else 1.0)

    var x_buf = ScratchBuf[DType.float64](2 * n * n, zero=True)
    var x = x_buf.ptr
    for col in range(n):
        var lr = w.unsafe_load(2 * col)
        var li = w.unsafe_load(2 * col + 1)
        var smin = EPS_F64 * (abs(lr) + abs(li))
        if eps_norm > smin:
            smin = eps_norm
        if _SMLNUM > smin:
            smin = _SMLNUM
        x.unsafe_store(2 * (col * n + col), 1.0)
        x.unsafe_store(2 * (col * n + col) + 1, 0.0)
        for rev in range(col):
            var k = col - 1 - rev
            var br: Float64 = 0.0
            var bi: Float64 = 0.0
            for j in range(k + 1, col + 1):
                var tidx = 2 * (k * n + j)
                var xidx = 2 * (j * n + col)
                var tr = t.unsafe_load(tidx)
                var ti = t.unsafe_load(tidx + 1)
                var xjr = x.unsafe_load(xidx)
                var xji = x.unsafe_load(xidx + 1)
                br -= tr * xjr - ti * xji
                bi -= tr * xji + ti * xjr
            var didx = 2 * (k * n + k)
            var dr = t.unsafe_load(didx) - lr
            var di = t.unsafe_load(didx + 1) - li
            if dlapy2(dr, di) < smin:
                dr = smin
                di = 0.0
            var q = cdiv[DType.float64](br, bi, dr, di)
            x.unsafe_store(2 * (k * n + col), q[0])
            x.unsafe_store(2 * (k * n + col) + 1, q[1])
            var mag = dlapy2(q[0], q[1])
            if mag > 1e100:
                var sf = 1.0 / mag
                for r in range(k, col + 1):
                    var ri = 2 * (r * n + col)
                    x.unsafe_store(ri, x.unsafe_load(ri) * sf)
                    x.unsafe_store(ri + 1, x.unsafe_load(ri + 1) * sf)

    # Back-transform V = Z @ X via Level-3 complex GEMM
    gemm_complex[DType.float64](
        OP_N, OP_N, n, n, n, 1.0, 0.0, z, n, x, n, 0.0, 0.0, v_out, n
    )
    _ = x_buf.count

    # ZGEBAK: diagonal scaling + reverse permutations
    for i in range(ilo, ihi + 1):
        var s = scale.unsafe_load(i)
        if s != 1.0:
            scal_real[DType.float64](2 * n, s, v_out.unsafe_offset(2 * i * n))
    for rev in range(ilo):
        var i = ilo - 1 - rev
        var k = Int(scale.unsafe_load(i))
        if k != i:
            for c in range(2 * n):
                var tval = v_out.unsafe_load(2 * i * n + c)
                v_out.unsafe_store(
                    2 * i * n + c, v_out.unsafe_load(2 * k * n + c)
                )
                v_out.unsafe_store(2 * k * n + c, tval)
    for i in range(ihi + 1, n):
        var k = Int(scale.unsafe_load(i))
        if k != i:
            for c in range(2 * n):
                var tval = v_out.unsafe_load(2 * i * n + c)
                v_out.unsafe_store(
                    2 * i * n + c, v_out.unsafe_load(2 * k * n + c)
                )
                v_out.unsafe_store(2 * k * n + c, tval)

    # Normalize every eigenvector column to unit Euclidean norm
    for c in range(n):
        var nrm = nrm2_complex[DType.float64](n, v_out.unsafe_offset(2 * c), n)
        var inv_n = (1.0 / nrm) if nrm > 0.0 else 0.0
        for r in range(n):
            var idx = 2 * (r * n + c)
            v_out.unsafe_store(idx, v_out.unsafe_load(idx) * inv_n)
            v_out.unsafe_store(idx + 1, v_out.unsafe_load(idx + 1) * inv_n)


def _eig_single_complex(
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    compute_v: Bool,
    w_cplx: Pointer[Float64, MutUntrackedOrigin],
    v_cplx: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Solve one ``n x n`` general complex eigenproblem in Complex128."""
    if n <= 0:
        return
    if n == 1:
        w_cplx.unsafe_store(0, a.unsafe_load(0))
        w_cplx.unsafe_store(1, a.unsafe_load(1))
        if compute_v:
            v_cplx.unsafe_store(0, 1.0)
            v_cplx.unsafe_store(1, 0.0)
        return
    var scale = ScratchBuf[DType.float64](n)
    var bal = _zgebal(n, a, scale.ptr)
    var ilo = bal[0]
    var ihi = bal[1]

    var tau = ScratchBuf[DType.float64](2 * n)
    _zgehrd(n, ilo, ihi, a, tau.ptr)

    var z = ScratchBuf[DType.float64](2 * n * n if compute_v else 2)
    if compute_v:
        for i in range(n):
            for j in range(n):
                var idx = 2 * (i * n + j)
                z.ptr.unsafe_store(idx, 1.0 if i == j else 0.0)
                z.ptr.unsafe_store(idx + 1, 0.0)
        var nh = ihi - ilo
        if nh > 1:
            unmqr_left_complex[DType.float64](
                False,
                nh,
                nh,
                nh - 1,
                a.unsafe_offset(2 * ((ilo + 1) * n + ilo)),
                n,
                tau.ptr.unsafe_offset(2 * ilo),
                z.ptr.unsafe_offset(2 * ((ilo + 1) * n + ilo + 1)),
                n,
            )

    _zhseqr(n, ilo, ihi, a, w_cplx, compute_v, z.ptr)
    if compute_v:
        _ztrevc_and_backtransform(
            n, ilo, ihi, scale.ptr, a, z.ptr, w_cplx, v_cplx
        )
    _ = scale.count
    _ = tau.count
    _ = z.count


# ---------------------------------------------------------------------------
# Public API: eig & eigvals (always complex output matching NumPy 2.5.5)
# ---------------------------------------------------------------------------


def eig(a: NDArray) raises -> EigResult:
    """Compute eigenvalues and right eigenvectors of a general square array."""
    assert_stacked_square(a)
    var res_code = common_type_1(a)
    assert_finite(a)
    var out_code = complex_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var w_shape = batch.copy()
    w_shape.append(m)
    var v_shape = batch.copy()
    v_shape.append(m)
    v_shape.append(m)

    var w_c128 = empty_result(w_shape, DTypeCode.COMPLEX128)
    var v_c128 = empty_result(v_shape, DTypeCode.COMPLEX128)
    if shape_size(batch) > 0 and m > 0:
        var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
        var a_work = cast_work(a, work_code)
        var bstrides = prefix_strides(a_work, nd - 2)
        var batch_count = shape_size(batch)
        var batch_ndim = len(batch)
        var index = List[Int](length=batch_ndim, fill=0)
        var rs = a_work.stride(nd - 2)
        var cs = a_work.stride(nd - 1)
        var w_buf = ScratchBuf[DType.float64](2 * m)
        var v_buf = ScratchBuf[DType.float64](2 * m * m)
        if not is_cplx:
            var a_buf = ScratchBuf[DType.float64](m * m)
            for cell in range(batch_count):
                var aoff = a_work.offset() + offset_at(
                    index, bstrides, batch_ndim
                )
                copy_mat_in_real[DType.float64](
                    a_work, aoff, m, m, rs, cs, a_buf.ptr
                )
                _eig_single_real(m, a_buf.ptr, True, w_buf.ptr, v_buf.ptr)
                copy_mat_out_complex[DType.float64](
                    w_buf.ptr, 1, m, w_c128, w_c128.offset() + cell * m * 16
                )
                copy_mat_out_complex[DType.float64](
                    v_buf.ptr, m, m, v_c128, v_c128.offset() + cell * m * m * 16
                )
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_buf.count
        else:
            var a_buf = ScratchBuf[DType.float64](2 * m * m)
            for cell in range(batch_count):
                var aoff = a_work.offset() + offset_at(
                    index, bstrides, batch_ndim
                )
                copy_mat_in_complex[DType.float64](
                    a_work, aoff, m, m, rs, cs, a_buf.ptr
                )
                _eig_single_complex(m, a_buf.ptr, True, w_buf.ptr, v_buf.ptr)
                copy_mat_out_complex[DType.float64](
                    w_buf.ptr, 1, m, w_c128, w_c128.offset() + cell * m * 16
                )
                copy_mat_out_complex[DType.float64](
                    v_buf.ptr, m, m, v_c128, v_c128.offset() + cell * m * m * 16
                )
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_buf.count
        _ = w_buf.count
        _ = v_buf.count
    var w_out = cast_work(w_c128, out_code)
    var v_out = cast_work(v_c128, out_code)
    return EigResult(w_out^, v_out^)


def eigvals(a: NDArray) raises -> NDArray:
    """Compute eigenvalues of a general square array (returns complex dtype)."""
    assert_stacked_square(a)
    var res_code = common_type_1(a)
    assert_finite(a)
    var out_code = complex_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var w_shape = batch.copy()
    w_shape.append(m)
    var w_c128 = empty_result(w_shape, DTypeCode.COMPLEX128)
    if shape_size(batch) > 0 and m > 0:
        var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
        var a_work = cast_work(a, work_code)
        var bstrides = prefix_strides(a_work, nd - 2)
        var batch_count = shape_size(batch)
        var batch_ndim = len(batch)
        var index = List[Int](length=batch_ndim, fill=0)
        var rs = a_work.stride(nd - 2)
        var cs = a_work.stride(nd - 1)
        var w_buf = ScratchBuf[DType.float64](2 * m)
        var dummy = ScratchBuf[DType.float64](2)
        if not is_cplx:
            var a_buf = ScratchBuf[DType.float64](m * m)
            for cell in range(batch_count):
                var aoff = a_work.offset() + offset_at(
                    index, bstrides, batch_ndim
                )
                copy_mat_in_real[DType.float64](
                    a_work, aoff, m, m, rs, cs, a_buf.ptr
                )
                _eig_single_real(m, a_buf.ptr, False, w_buf.ptr, dummy.ptr)
                copy_mat_out_complex[DType.float64](
                    w_buf.ptr, 1, m, w_c128, w_c128.offset() + cell * m * 16
                )
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_buf.count
        else:
            var a_buf = ScratchBuf[DType.float64](2 * m * m)
            for cell in range(batch_count):
                var aoff = a_work.offset() + offset_at(
                    index, bstrides, batch_ndim
                )
                copy_mat_in_complex[DType.float64](
                    a_work, aoff, m, m, rs, cs, a_buf.ptr
                )
                _eig_single_complex(m, a_buf.ptr, False, w_buf.ptr, dummy.ptr)
                copy_mat_out_complex[DType.float64](
                    w_buf.ptr, 1, m, w_c128, w_c128.offset() + cell * m * 16
                )
                if batch_ndim > 0:
                    _ = advance_odometer(index, batch, batch_ndim)
            _ = a_buf.count
        _ = w_buf.count
        _ = dummy.count
    return cast_work(w_c128, out_code)
