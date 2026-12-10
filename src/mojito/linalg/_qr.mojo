"""Blocked Compact-WY Householder QR factorization (``GEQRF``/``ORGQR``) for ``mojito.linalg``.

Implements:

* LAPACK-exact Householder generators ``larfg_real`` / ``larfg_complex`` with
  ``safmin`` underflow rescaling and real ``beta`` (even for complex inputs);
* Compact-WY block reflector builders ``larft_real`` / ``larft_complex`` and
  Level-3 ``GEMM`` applicators ``larfb_real`` / ``larfb_complex`` (``NB = 64``);
* Blocked ``geqrf`` and ``orgqr``/``ungqr`` + ``ormqr``/``unmqr`` (reused by
  Chan's R-SVD in ``_svd.mojo``);
* Public ``qr(a, mode='reduced' | 'complete')``, ``qr_r(a)``, and ``qr_raw(a)``.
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
    gemm_complex,
    gemm_real,
    nrm2_complex,
    nrm2_real,
    scal_complex,
    scal_real,
)
from mojito.linalg._common import (
    OP_H,
    OP_N,
    OP_T,
    SAFMIN_F32,
    SAFMIN_F64,
    QRRawResult,
    QRResult,
    ScratchBuf,
    advance_odometer,
    assert_stacked_2d,
    cast_work,
    cdiv,
    common_type_1,
    copy_mat_in_complex,
    copy_mat_in_real,
    copy_mat_out_complex,
    copy_mat_out_real,
    dlapy2,
    dlapy3,
    empty_result,
    libm_copysign,
    offset_at,
    prefix_shape,
    prefix_strides,
    value_error,
)


comptime _QR_NB: Int = 64


# ---------------------------------------------------------------------------
# Householder reflector generators (LAPACK DLARFG / ZLARFG)
# ---------------------------------------------------------------------------


def larfg_real[
    dt: DType
](
    n: Int,
    alpha: Scalar[dt],
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    incx: Int,
) -> Tuple[Scalar[dt], Scalar[dt]]:
    """Generate real Householder reflector ``H = I - tau * v * v^T`` with ``H * [alpha; x] = [beta; 0]``.

    Overwrites ``x`` with ``v[1:]`` and returns ``(beta, tau)``.
    """
    if n <= 1:
        return (alpha, Scalar[dt](0))
    var xnorm = nrm2_real[dt](n - 1, x, incx)
    if xnorm == 0.0:
        return (alpha, Scalar[dt](0))
    var a_f64 = Float64(alpha)
    var beta = -libm_copysign(dlapy2(a_f64, xnorm), a_f64)
    comptime safmin = Float64(SAFMIN_F32) if dt == DType.float32 else SAFMIN_F64
    var safmin_scaled = safmin / (
        1.1920928955078125e-7 if dt == DType.float32 else 2.220446049250313e-16
    )
    var knt = 0
    if abs(beta) < safmin_scaled:
        var rsafmn = 1.0 / safmin_scaled
        while abs(beta) < safmin_scaled and knt < 20:
            knt += 1
            for i in range(n - 1):
                x.unsafe_store(
                    i * incx,
                    Scalar[dt](Float64(x.unsafe_load(i * incx)) * rsafmn),
                )
            beta *= rsafmn
            a_f64 *= rsafmn
        xnorm = nrm2_real[dt](n - 1, x, incx)
        beta = -libm_copysign(dlapy2(a_f64, xnorm), a_f64)
    var tau = (beta - a_f64) / beta
    var scale = Scalar[dt](1.0 / (a_f64 - beta))
    if incx == 1:
        scal_real[dt](n - 1, scale, x)
    else:
        for i in range(n - 1):
            x.unsafe_store(i * incx, x.unsafe_load(i * incx) * scale)
    for _ in range(knt):
        beta *= safmin_scaled
    return (Scalar[dt](beta), Scalar[dt](tau))


def larfg_complex[
    dt: DType
](
    n: Int,
    ar: Scalar[dt],
    ai: Scalar[dt],
    x: Pointer[Scalar[dt], MutUntrackedOrigin],
    incx: Int,
) -> Tuple[Scalar[dt], Scalar[dt], Scalar[dt]]:
    """Generate complex Householder reflector ``H = I - tau * v * v^H`` with ``H^H * [a; x] = [beta; 0]``.

    ``beta`` is always strictly real. Overwrites ``x`` with ``v[1:]`` and
    returns ``(beta_real, tau_re, tau_im)``.
    """
    if n <= 0:
        return (Scalar[dt](0), Scalar[dt](0), Scalar[dt](0))
    var xnorm = nrm2_complex[dt](n - 1, x, incx) if n > 1 else 0.0
    var alpr = Float64(ar)
    var alpi = Float64(ai)
    if xnorm == 0.0 and alpi == 0.0:
        return (ar, Scalar[dt](0), Scalar[dt](0))
    var beta = -libm_copysign(dlapy3(alpr, alpi, xnorm), alpr)
    comptime safmin = Float64(SAFMIN_F32) if dt == DType.float32 else SAFMIN_F64
    var safmin_scaled = safmin / (
        1.1920928955078125e-7 if dt == DType.float32 else 2.220446049250313e-16
    )
    var knt = 0
    if abs(beta) < safmin_scaled:
        var rsafmn = 1.0 / safmin_scaled
        while abs(beta) < safmin_scaled and knt < 20:
            knt += 1
            for i in range(n - 1):
                var idx = 2 * i * incx
                x.unsafe_store(
                    idx, Scalar[dt](Float64(x.unsafe_load(idx)) * rsafmn)
                )
                x.unsafe_store(
                    idx + 1,
                    Scalar[dt](Float64(x.unsafe_load(idx + 1)) * rsafmn),
                )
            beta *= rsafmn
            alpr *= rsafmn
            alpi *= rsafmn
        xnorm = nrm2_complex[dt](n - 1, x, incx) if n > 1 else 0.0
        beta = -libm_copysign(dlapy3(alpr, alpi, xnorm), alpr)
    var tau_r = (beta - alpr) / beta
    var tau_i = -alpi / beta
    var inv_diff = cdiv[DType.float64](1.0, 0.0, alpr - beta, alpi)
    var sr = Scalar[dt](inv_diff[0])
    var si = Scalar[dt](inv_diff[1])
    for i in range(n - 1):
        var idx = 2 * i * incx
        var xr = x.unsafe_load(idx)
        var xi = x.unsafe_load(idx + 1)
        x.unsafe_store(idx, sr * xr - si * xi)
        x.unsafe_store(idx + 1, sr * xi + si * xr)
    for _ in range(knt):
        beta *= safmin_scaled
    return (Scalar[dt](beta), Scalar[dt](tau_r), Scalar[dt](tau_i))


# ---------------------------------------------------------------------------
# Blocked Compact-WY Real QR (GEQR2, LARFT, LARFB, GEQRF, ORMQR, ORGQR)
# ---------------------------------------------------------------------------


def _geqr2_real[
    dt: DType
](
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
    work: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Unblocked real Householder QR on ``m x n`` panel ``A``."""
    var k = m if m < n else n
    for i in range(k):
        var res = larfg_real[dt](
            m - i,
            a.unsafe_load(i * lda + i),
            a.unsafe_offset((i + 1) * lda + i),
            lda,
        )
        var beta = res[0]
        var t = res[1]
        tau.unsafe_store(i, t)
        a.unsafe_store(i * lda + i, Scalar[dt](1))
        var rem_cols = n - i - 1
        if rem_cols > 0 and t != Scalar[dt](0):
            # work[0..rem_cols) = v^T * A[i:m, i+1:n]
            for c in range(rem_cols):
                work.unsafe_store(c, a.unsafe_load(i * lda + i + 1 + c))
            for r in range(i + 1, m):
                var vr = a.unsafe_load(r * lda + i)
                if vr != Scalar[dt](0):
                    axpy_real[dt](
                        rem_cols, vr, a.unsafe_offset(r * lda + i + 1), work
                    )
            # A[i:m, i+1:n] -= tau * v * work
            axpy_real[dt](rem_cols, -t, work, a.unsafe_offset(i * lda + i + 1))
            for r in range(i + 1, m):
                var mult = -t * a.unsafe_load(r * lda + i)
                if mult != Scalar[dt](0):
                    axpy_real[dt](
                        rem_cols, mult, work, a.unsafe_offset(r * lda + i + 1)
                    )
        a.unsafe_store(i * lda + i, beta)


def _extract_v_and_larft_real[
    dt: DType
](
    m: Int,
    ib: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
    v_mat: Pointer[Scalar[dt], MutUntrackedOrigin],
    t_mat: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Extract unit lower-trapezoidal ``V`` (``m x ib``) and build upper-triangular ``T`` (``ib x ib``).
    """
    # Pack V (m x ib, row-major)
    for r in range(m):
        for c in range(ib):
            if r > c:
                v_mat.unsafe_store(r * ib + c, a.unsafe_load(r * lda + c))
            elif r == c:
                v_mat.unsafe_store(r * ib + c, Scalar[dt](1))
            else:
                v_mat.unsafe_store(r * ib + c, Scalar[dt](0))
    # Zero T (ib x ib)
    for idx in range(ib * ib):
        t_mat.unsafe_store(idx, Scalar[dt](0))
    # LARFT forward columnwise: T[0:i, i] = -tau[i] * T[0:i, 0:i] * (V[:, 0:i]^T * v_i)
    var tmp = ScratchBuf[dt](ib)
    for i in range(ib):
        var ti = tau.unsafe_load(i)
        t_mat.unsafe_store(i * ib + i, ti)
        if ti == Scalar[dt](0) or i == 0:
            continue
        for c in range(i):
            var s = Scalar[dt](0)
            for r in range(i, m):
                s += v_mat.unsafe_load(r * ib + c) * v_mat.unsafe_load(
                    r * ib + i
                )
            tmp.ptr.unsafe_store(c, -ti * s)
        for r in range(i):
            var s = Scalar[dt](0)
            for c in range(r, i):
                s += t_mat.unsafe_load(r * ib + c) * tmp.ptr.unsafe_load(c)
            t_mat.unsafe_store(r * ib + i, s)
    _ = tmp.count


def _larfb_left_real[
    dt: DType
](
    trans: Bool,
    m: Int,
    n: Int,
    ib: Int,
    v_mat: Pointer[Scalar[dt], MutUntrackedOrigin],
    t_mat: Pointer[Scalar[dt], MutUntrackedOrigin],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
    w1: Pointer[Scalar[dt], MutUntrackedOrigin],
    w2: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Apply block reflector ``H`` (``trans=False``) or ``H^T`` (``trans=True``) from the left to ``C`` (``m x n``).
    """
    if m <= 0 or n <= 0 or ib <= 0:
        return
    # w1 (ib x n) = V^T * C
    gemm_real[dt](
        True,
        False,
        ib,
        n,
        m,
        Scalar[dt](1),
        v_mat,
        ib,
        c,
        ldc,
        Scalar[dt](0),
        w1,
        n,
    )
    # w2 (ib x n) = op(T) * w1
    gemm_real[dt](
        trans,
        False,
        ib,
        n,
        ib,
        Scalar[dt](1),
        t_mat,
        ib,
        w1,
        n,
        Scalar[dt](0),
        w2,
        n,
    )
    # C -= V * w2
    gemm_real[dt](
        False,
        False,
        m,
        n,
        ib,
        Scalar[dt](-1),
        v_mat,
        ib,
        w2,
        n,
        Scalar[dt](1),
        c,
        ldc,
    )


def geqrf_real[
    dt: DType
](
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Blocked Compact-WY real Householder QR ``A = Q * R`` (``NB = 64``)."""
    var k = m if m < n else n
    if k <= 0:
        return
    var nb = _QR_NB if k > _QR_NB else k
    var work = ScratchBuf[dt](n)
    if k <= _QR_NB:
        _geqr2_real[dt](m, n, a, lda, tau, work.ptr)
        _ = work.count
        return
    var v_buf = ScratchBuf[dt](m * nb)
    var t_buf = ScratchBuf[dt](nb * nb)
    var w1_buf = ScratchBuf[dt](nb * n)
    var w2_buf = ScratchBuf[dt](nb * n)
    var j = 0
    while j < k:
        var ib = nb if (k - j) >= nb else (k - j)
        _geqr2_real[dt](
            m - j,
            ib,
            a.unsafe_offset(j * lda + j),
            lda,
            tau.unsafe_offset(j),
            work.ptr,
        )
        var rem_cols = n - j - ib
        if rem_cols > 0:
            _extract_v_and_larft_real[dt](
                m - j,
                ib,
                a.unsafe_offset(j * lda + j),
                lda,
                tau.unsafe_offset(j),
                v_buf.ptr,
                t_buf.ptr,
            )
            _larfb_left_real[dt](
                True,
                m - j,
                rem_cols,
                ib,
                v_buf.ptr,
                t_buf.ptr,
                a.unsafe_offset(j * lda + j + ib),
                lda,
                w1_buf.ptr,
                w2_buf.ptr,
            )
        j += ib
    _ = work.count
    _ = v_buf.count
    _ = t_buf.count
    _ = w1_buf.count
    _ = w2_buf.count


def ormqr_left_real[
    dt: DType
](
    trans: Bool,
    m: Int,
    n: Int,
    k: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
):
    """Multiply ``C`` (``m x n``) on the left by ``Q`` (``trans=False``) or ``Q^T`` (``trans=True``) from ``geqrf_real``.
    """
    if m <= 0 or n <= 0 or k <= 0:
        return
    var nb = _QR_NB if k > _QR_NB else k
    var v_buf = ScratchBuf[dt](m * nb)
    var t_buf = ScratchBuf[dt](nb * nb)
    var w1_buf = ScratchBuf[dt](nb * n)
    var w2_buf = ScratchBuf[dt](nb * n)
    if trans:
        # Q^T = H_{k-1} ... H_0 -> apply panels forward
        var j = 0
        while j < k:
            var ib = nb if (k - j) >= nb else (k - j)
            _extract_v_and_larft_real[dt](
                m - j,
                ib,
                a.unsafe_offset(j * lda + j),
                lda,
                tau.unsafe_offset(j),
                v_buf.ptr,
                t_buf.ptr,
            )
            _larfb_left_real[dt](
                True,
                m - j,
                n,
                ib,
                v_buf.ptr,
                t_buf.ptr,
                c.unsafe_offset(j * ldc),
                ldc,
                w1_buf.ptr,
                w2_buf.ptr,
            )
            j += ib
    else:
        # Q = H_0 ... H_{k-1} -> apply panels backward
        var num_blocks = (k + nb - 1) // nb
        for b_rev in range(num_blocks):
            var b = num_blocks - 1 - b_rev
            var j = b * nb
            var ib = nb if (k - j) >= nb else (k - j)
            _extract_v_and_larft_real[dt](
                m - j,
                ib,
                a.unsafe_offset(j * lda + j),
                lda,
                tau.unsafe_offset(j),
                v_buf.ptr,
                t_buf.ptr,
            )
            _larfb_left_real[dt](
                False,
                m - j,
                n,
                ib,
                v_buf.ptr,
                t_buf.ptr,
                c.unsafe_offset(j * ldc),
                ldc,
                w1_buf.ptr,
                w2_buf.ptr,
            )
    _ = v_buf.count
    _ = t_buf.count
    _ = w1_buf.count
    _ = w2_buf.count


def orgqr_real[
    dt: DType
](
    m: Int,
    mc: Int,
    k: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
    q: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldq: Int,
):
    """Generate explicit ``m x mc`` orthonormal ``Q`` from ``k`` real reflectors.
    """
    for i in range(m):
        for j in range(mc):
            q.unsafe_store(
                i * ldq + j, Scalar[dt](1) if i == j else Scalar[dt](0)
            )
    if k <= 0 or mc <= 0:
        return
    ormqr_left_real[dt](False, m, mc, k, a, lda, tau, q, ldq)


# ---------------------------------------------------------------------------
# Blocked Compact-WY Complex QR (GEQR2, LARFT, LARFB, GEQRF, UNMQR, UNGQR)
# ---------------------------------------------------------------------------


def _geqr2_complex[
    dt: DType
](
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
    work: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Unblocked complex Householder QR on ``m x n`` panel ``A``."""
    var k = m if m < n else n
    for i in range(k):
        var didx = 2 * (i * lda + i)
        var res = larfg_complex[dt](
            m - i,
            a.unsafe_load(didx),
            a.unsafe_load(didx + 1),
            a.unsafe_offset(2 * ((i + 1) * lda + i)),
            lda,
        )
        var beta = res[0]
        var tr = res[1]
        var ti = res[2]
        tau.unsafe_store(2 * i, tr)
        tau.unsafe_store(2 * i + 1, ti)
        a.unsafe_store(didx, Scalar[dt](1))
        a.unsafe_store(didx + 1, Scalar[dt](0))
        var rem_cols = n - i - 1
        if rem_cols > 0 and (tr != Scalar[dt](0) or ti != Scalar[dt](0)):
            # Apply H^H = I - conj(tau) * v * v^H:
            # work[0..rem_cols) = v^H * A[i:m, i+1:n]
            for c in range(rem_cols):
                var cidx = 2 * (i * lda + i + 1 + c)
                work.unsafe_store(2 * c, a.unsafe_load(cidx))
                work.unsafe_store(2 * c + 1, a.unsafe_load(cidx + 1))
            for r in range(i + 1, m):
                var vidx = 2 * (r * lda + i)
                var vr = a.unsafe_load(vidx)
                var vi = -a.unsafe_load(vidx + 1)  # conj(v[r])
                if vr != Scalar[dt](0) or vi != Scalar[dt](0):
                    axpy_complex[dt](
                        rem_cols,
                        vr,
                        vi,
                        a.unsafe_offset(2 * (r * lda + i + 1)),
                        work,
                    )
            # A[i:m, i+1:n] -= conj(tau) * v * work
            var ctr = -tr
            var cti = ti  # -conj(tau) = -tr + i*ti
            axpy_complex[dt](
                rem_cols,
                ctr,
                cti,
                work,
                a.unsafe_offset(2 * (i * lda + i + 1)),
            )
            for r in range(i + 1, m):
                var vidx = 2 * (r * lda + i)
                var vr = a.unsafe_load(vidx)
                var vi = a.unsafe_load(vidx + 1)
                var mr = ctr * vr - cti * vi
                var mi = ctr * vi + cti * vr
                if mr != Scalar[dt](0) or mi != Scalar[dt](0):
                    axpy_complex[dt](
                        rem_cols,
                        mr,
                        mi,
                        work,
                        a.unsafe_offset(2 * (r * lda + i + 1)),
                    )
        a.unsafe_store(didx, beta)
        a.unsafe_store(didx + 1, Scalar[dt](0))


def _extract_v_and_larft_complex[
    dt: DType
](
    m: Int,
    ib: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
    v_mat: Pointer[Scalar[dt], MutUntrackedOrigin],
    t_mat: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Extract complex unit lower-trapezoidal ``V`` and build upper-triangular ``T``.
    """
    for r in range(m):
        for c in range(ib):
            var vidx = 2 * (r * ib + c)
            if r > c:
                var aidx = 2 * (r * lda + c)
                v_mat.unsafe_store(vidx, a.unsafe_load(aidx))
                v_mat.unsafe_store(vidx + 1, a.unsafe_load(aidx + 1))
            elif r == c:
                v_mat.unsafe_store(vidx, Scalar[dt](1))
                v_mat.unsafe_store(vidx + 1, Scalar[dt](0))
            else:
                v_mat.unsafe_store(vidx, Scalar[dt](0))
                v_mat.unsafe_store(vidx + 1, Scalar[dt](0))
    for idx in range(2 * ib * ib):
        t_mat.unsafe_store(idx, Scalar[dt](0))
    var tmp = ScratchBuf[dt](2 * ib)
    for i in range(ib):
        var tr = tau.unsafe_load(2 * i)
        var ti = tau.unsafe_load(2 * i + 1)
        t_mat.unsafe_store(2 * (i * ib + i), tr)
        t_mat.unsafe_store(2 * (i * ib + i) + 1, ti)
        if (tr == Scalar[dt](0) and ti == Scalar[dt](0)) or i == 0:
            continue
        for c in range(i):
            var sr = Scalar[dt](0)
            var si = Scalar[dt](0)
            for r in range(i, m):
                var i1 = 2 * (r * ib + c)
                var i2 = 2 * (r * ib + i)
                var vcr = v_mat.unsafe_load(i1)
                var vci = -v_mat.unsafe_load(i1 + 1)  # conj(V[r, c])
                var vir = v_mat.unsafe_load(i2)
                var vii = v_mat.unsafe_load(i2 + 1)
                sr += vcr * vir - vci * vii
                si += vcr * vii + vci * vir
            # -tau[i] * s
            tmp.ptr.unsafe_store(2 * c, -(tr * sr - ti * si))
            tmp.ptr.unsafe_store(2 * c + 1, -(tr * si + ti * sr))
        for r in range(i):
            var sr = Scalar[dt](0)
            var si = Scalar[dt](0)
            for c in range(r, i):
                var tidx = 2 * (r * ib + c)
                var trc = t_mat.unsafe_load(tidx)
                var tic = t_mat.unsafe_load(tidx + 1)
                var xr = tmp.ptr.unsafe_load(2 * c)
                var xi = tmp.ptr.unsafe_load(2 * c + 1)
                sr += trc * xr - tic * xi
                si += trc * xi + tic * xr
            t_mat.unsafe_store(2 * (r * ib + i), sr)
            t_mat.unsafe_store(2 * (r * ib + i) + 1, si)
    _ = tmp.count


def _larfb_left_complex[
    dt: DType
](
    conj_trans: Bool,
    m: Int,
    n: Int,
    ib: Int,
    v_mat: Pointer[Scalar[dt], MutUntrackedOrigin],
    t_mat: Pointer[Scalar[dt], MutUntrackedOrigin],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
    w1: Pointer[Scalar[dt], MutUntrackedOrigin],
    w2: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Apply complex block reflector ``H`` (``False``) or ``H^H`` (``True``) to ``C``.
    """
    if m <= 0 or n <= 0 or ib <= 0:
        return
    # w1 = V^H * C
    gemm_complex[dt](
        OP_H,
        OP_N,
        ib,
        n,
        m,
        Scalar[dt](1),
        Scalar[dt](0),
        v_mat,
        ib,
        c,
        ldc,
        Scalar[dt](0),
        Scalar[dt](0),
        w1,
        n,
    )
    # w2 = op(T) * w1
    var t_op = OP_H if conj_trans else OP_N
    gemm_complex[dt](
        t_op,
        OP_N,
        ib,
        n,
        ib,
        Scalar[dt](1),
        Scalar[dt](0),
        t_mat,
        ib,
        w1,
        n,
        Scalar[dt](0),
        Scalar[dt](0),
        w2,
        n,
    )
    # C -= V * w2
    gemm_complex[dt](
        OP_N,
        OP_N,
        m,
        n,
        ib,
        Scalar[dt](-1),
        Scalar[dt](0),
        v_mat,
        ib,
        w2,
        n,
        Scalar[dt](1),
        Scalar[dt](0),
        c,
        ldc,
    )


def geqrf_complex[
    dt: DType
](
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Blocked Compact-WY complex Householder QR ``A = Q * R`` (``NB = 64``)."""
    var k = m if m < n else n
    if k <= 0:
        return
    var nb = _QR_NB if k > _QR_NB else k
    var work = ScratchBuf[dt](2 * n)
    if k <= _QR_NB:
        _geqr2_complex[dt](m, n, a, lda, tau, work.ptr)
        _ = work.count
        return
    var v_buf = ScratchBuf[dt](2 * m * nb)
    var t_buf = ScratchBuf[dt](2 * nb * nb)
    var w1_buf = ScratchBuf[dt](2 * nb * n)
    var w2_buf = ScratchBuf[dt](2 * nb * n)
    var j = 0
    while j < k:
        var ib = nb if (k - j) >= nb else (k - j)
        _geqr2_complex[dt](
            m - j,
            ib,
            a.unsafe_offset(2 * (j * lda + j)),
            lda,
            tau.unsafe_offset(2 * j),
            work.ptr,
        )
        var rem_cols = n - j - ib
        if rem_cols > 0:
            _extract_v_and_larft_complex[dt](
                m - j,
                ib,
                a.unsafe_offset(2 * (j * lda + j)),
                lda,
                tau.unsafe_offset(2 * j),
                v_buf.ptr,
                t_buf.ptr,
            )
            _larfb_left_complex[dt](
                True,
                m - j,
                rem_cols,
                ib,
                v_buf.ptr,
                t_buf.ptr,
                a.unsafe_offset(2 * (j * lda + j + ib)),
                lda,
                w1_buf.ptr,
                w2_buf.ptr,
            )
        j += ib
    _ = work.count
    _ = v_buf.count
    _ = t_buf.count
    _ = w1_buf.count
    _ = w2_buf.count


def unmqr_left_complex[
    dt: DType
](
    conj_trans: Bool,
    m: Int,
    n: Int,
    k: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
    c: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldc: Int,
):
    """Multiply complex ``C`` (``m x n``) on the left by ``Q`` or ``Q^H``."""
    if m <= 0 or n <= 0 or k <= 0:
        return
    var nb = _QR_NB if k > _QR_NB else k
    var v_buf = ScratchBuf[dt](2 * m * nb)
    var t_buf = ScratchBuf[dt](2 * nb * nb)
    var w1_buf = ScratchBuf[dt](2 * nb * n)
    var w2_buf = ScratchBuf[dt](2 * nb * n)
    if conj_trans:
        var j = 0
        while j < k:
            var ib = nb if (k - j) >= nb else (k - j)
            _extract_v_and_larft_complex[dt](
                m - j,
                ib,
                a.unsafe_offset(2 * (j * lda + j)),
                lda,
                tau.unsafe_offset(2 * j),
                v_buf.ptr,
                t_buf.ptr,
            )
            _larfb_left_complex[dt](
                True,
                m - j,
                n,
                ib,
                v_buf.ptr,
                t_buf.ptr,
                c.unsafe_offset(2 * j * ldc),
                ldc,
                w1_buf.ptr,
                w2_buf.ptr,
            )
            j += ib
    else:
        var num_blocks = (k + nb - 1) // nb
        for b_rev in range(num_blocks):
            var b = num_blocks - 1 - b_rev
            var j = b * nb
            var ib = nb if (k - j) >= nb else (k - j)
            _extract_v_and_larft_complex[dt](
                m - j,
                ib,
                a.unsafe_offset(2 * (j * lda + j)),
                lda,
                tau.unsafe_offset(2 * j),
                v_buf.ptr,
                t_buf.ptr,
            )
            _larfb_left_complex[dt](
                False,
                m - j,
                n,
                ib,
                v_buf.ptr,
                t_buf.ptr,
                c.unsafe_offset(2 * j * ldc),
                ldc,
                w1_buf.ptr,
                w2_buf.ptr,
            )
    _ = v_buf.count
    _ = t_buf.count
    _ = w1_buf.count
    _ = w2_buf.count


def ungqr_complex[
    dt: DType
](
    m: Int,
    mc: Int,
    k: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    tau: Pointer[Scalar[dt], MutUntrackedOrigin],
    q: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldq: Int,
):
    """Generate explicit complex ``m x mc`` unitary ``Q`` from ``k`` reflectors.
    """
    for i in range(m):
        for j in range(mc):
            var qidx = 2 * (i * ldq + j)
            q.unsafe_store(qidx, Scalar[dt](1) if i == j else Scalar[dt](0))
            q.unsafe_store(qidx + 1, Scalar[dt](0))
    if k <= 0 or mc <= 0:
        return
    unmqr_left_complex[dt](False, m, mc, k, a, lda, tau, q, ldq)


# ---------------------------------------------------------------------------
# Public API: qr, qr_r, qr_raw
# ---------------------------------------------------------------------------


def _qr_full_batched_real[
    dt: DType
](a: NDArray, mut q_out: NDArray, mut r_out: NDArray, mc: Int,):
    """Batched real ``qr(a, mode='reduced' | 'complete')`` driver."""
    comptime itemsize = Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var a_buf = ScratchBuf[dt](m * n)
    var tau_buf = ScratchBuf[dt](k)
    var q_buf = ScratchBuf[dt](m * mc)
    var r_buf = ScratchBuf[dt](mc * n)
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        if m > 0 and n > 0:
            copy_mat_in_real[dt](a, aoff, m, n, rs, cs, a_buf.ptr)
            geqrf_real[dt](m, n, a_buf.ptr, n, tau_buf.ptr)
        orgqr_real[dt](m, mc, k, a_buf.ptr, n, tau_buf.ptr, q_buf.ptr, mc)
        for i in range(mc):
            for j in range(n):
                if j >= i and i < m:
                    r_buf.ptr.unsafe_store(
                        i * n + j, a_buf.ptr.unsafe_load(i * n + j)
                    )
                else:
                    r_buf.ptr.unsafe_store(i * n + j, Scalar[dt](0))
        if m * mc > 0:
            copy_mat_out_real[dt](
                q_buf.ptr,
                m,
                mc,
                q_out,
                q_out.offset() + cell * m * mc * itemsize,
            )
        if mc * n > 0:
            copy_mat_out_real[dt](
                r_buf.ptr,
                mc,
                n,
                r_out,
                r_out.offset() + cell * mc * n * itemsize,
            )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a_buf.count
    _ = tau_buf.count
    _ = q_buf.count
    _ = r_buf.count


def _qr_full_batched_complex[
    dt: DType
](a: NDArray, mut q_out: NDArray, mut r_out: NDArray, mc: Int,):
    """Batched complex ``qr(a, mode='reduced' | 'complete')`` driver."""
    comptime itemsize = 2 * Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var a_buf = ScratchBuf[dt](2 * m * n)
    var tau_buf = ScratchBuf[dt](2 * k)
    var q_buf = ScratchBuf[dt](2 * m * mc)
    var r_buf = ScratchBuf[dt](2 * mc * n)
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        if m > 0 and n > 0:
            copy_mat_in_complex[dt](a, aoff, m, n, rs, cs, a_buf.ptr)
            geqrf_complex[dt](m, n, a_buf.ptr, n, tau_buf.ptr)
        ungqr_complex[dt](m, mc, k, a_buf.ptr, n, tau_buf.ptr, q_buf.ptr, mc)
        for i in range(mc):
            for j in range(n):
                var ridx = 2 * (i * n + j)
                if j >= i and i < m:
                    r_buf.ptr.unsafe_store(ridx, a_buf.ptr.unsafe_load(ridx))
                    r_buf.ptr.unsafe_store(
                        ridx + 1, a_buf.ptr.unsafe_load(ridx + 1)
                    )
                else:
                    r_buf.ptr.unsafe_store(ridx, Scalar[dt](0))
                    r_buf.ptr.unsafe_store(ridx + 1, Scalar[dt](0))
        if m * mc > 0:
            copy_mat_out_complex[dt](
                q_buf.ptr,
                m,
                mc,
                q_out,
                q_out.offset() + cell * m * mc * itemsize,
            )
        if mc * n > 0:
            copy_mat_out_complex[dt](
                r_buf.ptr,
                mc,
                n,
                r_out,
                r_out.offset() + cell * mc * n * itemsize,
            )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a_buf.count
    _ = tau_buf.count
    _ = q_buf.count
    _ = r_buf.count


def qr(a: NDArray, mode: String = "reduced") raises -> QRResult:
    """Compute the QR factorization ``a = Q @ R`` (``mode='reduced'`` or ``'complete'``).

    For NumPy's ``mode='r'`` and ``mode='raw'``, use :func:`qr_r` and
    :func:`qr_raw` (Divergence ``LA-D1``).
    """
    if mode != "reduced" and mode != "complete":
        if mode == "r":
            raise value_error(
                "Use mojito.linalg.qr_r(a) for mode='r' (static return type,"
                " LA-D1)"
            )
        if mode == "raw":
            raise value_error(
                "Use mojito.linalg.qr_raw(a) for mode='raw' (static return"
                " type, LA-D1)"
            )
        raise value_error(String("Unrecognized mode '", mode, "'"))
    assert_stacked_2d(a)
    var res_code = common_type_1(a)
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var mc = m if (mode == "complete" and m > n) else k
    var batch = prefix_shape(a, nd - 2)
    var q_shape = batch.copy()
    q_shape.append(m)
    q_shape.append(mc)
    var r_shape = batch.copy()
    r_shape.append(mc)
    r_shape.append(n)
    var q_out = empty_result(q_shape, res_code)
    var r_out = empty_result(r_shape, res_code)
    if shape_size(batch) == 0:
        return QRResult(q_out^, r_out^)
    var work = cast_work(a, res_code)
    if res_code == DTypeCode.FLOAT64:
        _qr_full_batched_real[DType.float64](work, q_out, r_out, mc)
    elif res_code == DTypeCode.FLOAT32:
        _qr_full_batched_real[DType.float32](work, q_out, r_out, mc)
    elif res_code == DTypeCode.COMPLEX128:
        _qr_full_batched_complex[DType.float64](work, q_out, r_out, mc)
    else:
        _qr_full_batched_complex[DType.float32](work, q_out, r_out, mc)
    return QRResult(q_out^, r_out^)


def _qr_r_batched_real[dt: DType](a: NDArray, mut r_out: NDArray):
    """Batched real ``qr_r`` computing only upper-triangular ``R``."""
    comptime itemsize = Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var a_buf = ScratchBuf[dt](m * n)
    var tau_buf = ScratchBuf[dt](k)
    var r_buf = ScratchBuf[dt](k * n)
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        copy_mat_in_real[dt](a, aoff, m, n, rs, cs, a_buf.ptr)
        geqrf_real[dt](m, n, a_buf.ptr, n, tau_buf.ptr)
        for i in range(k):
            for j in range(n):
                r_buf.ptr.unsafe_store(
                    i * n + j,
                    a_buf.ptr.unsafe_load(i * n + j) if j
                    >= i else Scalar[dt](0),
                )
        copy_mat_out_real[dt](
            r_buf.ptr, k, n, r_out, r_out.offset() + cell * k * n * itemsize
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a_buf.count
    _ = tau_buf.count
    _ = r_buf.count


def _qr_r_batched_complex[dt: DType](a: NDArray, mut r_out: NDArray):
    """Batched complex ``qr_r`` computing only upper-triangular ``R``."""
    comptime itemsize = 2 * Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var a_buf = ScratchBuf[dt](2 * m * n)
    var tau_buf = ScratchBuf[dt](2 * k)
    var r_buf = ScratchBuf[dt](2 * k * n)
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        copy_mat_in_complex[dt](a, aoff, m, n, rs, cs, a_buf.ptr)
        geqrf_complex[dt](m, n, a_buf.ptr, n, tau_buf.ptr)
        for i in range(k):
            for j in range(n):
                var idx = 2 * (i * n + j)
                if j >= i:
                    r_buf.ptr.unsafe_store(idx, a_buf.ptr.unsafe_load(idx))
                    r_buf.ptr.unsafe_store(
                        idx + 1, a_buf.ptr.unsafe_load(idx + 1)
                    )
                else:
                    r_buf.ptr.unsafe_store(idx, Scalar[dt](0))
                    r_buf.ptr.unsafe_store(idx + 1, Scalar[dt](0))
        copy_mat_out_complex[dt](
            r_buf.ptr, k, n, r_out, r_out.offset() + cell * k * n * itemsize
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a_buf.count
    _ = tau_buf.count
    _ = r_buf.count


def qr_r(a: NDArray) raises -> NDArray:
    """Compute only the upper-triangular ``R`` factor (NumPy ``qr(a, mode='r')``).
    """
    assert_stacked_2d(a)
    var res_code = common_type_1(a)
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var r_shape = prefix_shape(a, nd - 2)
    r_shape.append(k)
    r_shape.append(n)
    var r_out = empty_result(r_shape, res_code)
    if r_out.size() == 0:
        return r_out^
    var work = cast_work(a, res_code)
    if res_code == DTypeCode.FLOAT64:
        _qr_r_batched_real[DType.float64](work, r_out)
    elif res_code == DTypeCode.FLOAT32:
        _qr_r_batched_real[DType.float32](work, r_out)
    elif res_code == DTypeCode.COMPLEX128:
        _qr_r_batched_complex[DType.float64](work, r_out)
    else:
        _qr_r_batched_complex[DType.float32](work, r_out)
    return r_out^


def _qr_raw_batched_real[
    dt: DType
](a: NDArray, mut h_out: NDArray, mut tau_out: NDArray):
    """Batched real ``qr_raw`` outputting transposed ``h`` ``(..., N, M)`` and ``tau``.
    """
    comptime itemsize = Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var a_buf = ScratchBuf[dt](m * n)
    var ht_buf = ScratchBuf[dt](n * m)
    var tau_buf = ScratchBuf[dt](k)
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        copy_mat_in_real[dt](a, aoff, m, n, rs, cs, a_buf.ptr)
        geqrf_real[dt](m, n, a_buf.ptr, n, tau_buf.ptr)
        for i in range(m):
            for j in range(n):
                ht_buf.ptr.unsafe_store(
                    j * m + i, a_buf.ptr.unsafe_load(i * n + j)
                )
        copy_mat_out_real[dt](
            ht_buf.ptr, n, m, h_out, h_out.offset() + cell * n * m * itemsize
        )
        copy_mat_out_real[dt](
            tau_buf.ptr, 1, k, tau_out, tau_out.offset() + cell * k * itemsize
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a_buf.count
    _ = ht_buf.count
    _ = tau_buf.count


def _qr_raw_batched_complex[
    dt: DType
](a: NDArray, mut h_out: NDArray, mut tau_out: NDArray):
    """Batched complex ``qr_raw`` outputting transposed ``h`` ``(..., N, M)`` and ``tau``.
    """
    comptime itemsize = 2 * Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var a_buf = ScratchBuf[dt](2 * m * n)
    var ht_buf = ScratchBuf[dt](2 * n * m)
    var tau_buf = ScratchBuf[dt](2 * k)
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        copy_mat_in_complex[dt](a, aoff, m, n, rs, cs, a_buf.ptr)
        geqrf_complex[dt](m, n, a_buf.ptr, n, tau_buf.ptr)
        for i in range(m):
            for j in range(n):
                var src_i = 2 * (i * n + j)
                var dst_i = 2 * (j * m + i)
                ht_buf.ptr.unsafe_store(dst_i, a_buf.ptr.unsafe_load(src_i))
                ht_buf.ptr.unsafe_store(
                    dst_i + 1, a_buf.ptr.unsafe_load(src_i + 1)
                )
        copy_mat_out_complex[dt](
            ht_buf.ptr, n, m, h_out, h_out.offset() + cell * n * m * itemsize
        )
        copy_mat_out_complex[dt](
            tau_buf.ptr, 1, k, tau_out, tau_out.offset() + cell * k * itemsize
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a_buf.count
    _ = ht_buf.count
    _ = tau_buf.count


def qr_raw(a: NDArray) raises -> QRRawResult:
    """Compute raw Householder reflectors ``(h, tau)`` (NumPy ``qr(a, mode='raw')``).
    """
    assert_stacked_2d(a)
    var res_code = common_type_1(a)
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(a, nd - 2)
    var h_shape = batch.copy()
    h_shape.append(n)
    h_shape.append(m)
    var tau_shape = batch.copy()
    tau_shape.append(k)
    var h_out = empty_result(h_shape, res_code)
    var tau_out = empty_result(tau_shape, res_code)
    if h_out.size() == 0:
        return QRRawResult(h_out^, tau_out^)
    var work = cast_work(a, res_code)
    if res_code == DTypeCode.FLOAT64:
        _qr_raw_batched_real[DType.float64](work, h_out, tau_out)
    elif res_code == DTypeCode.FLOAT32:
        _qr_raw_batched_real[DType.float32](work, h_out, tau_out)
    elif res_code == DTypeCode.COMPLEX128:
        _qr_raw_batched_complex[DType.float64](work, h_out, tau_out)
    else:
        _qr_raw_batched_complex[DType.float32](work, h_out, tau_out)
    return QRRawResult(h_out^, tau_out^)
