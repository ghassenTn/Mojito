"""Singular Value Decomposition and SVD-derived solvers for ``mojito.linalg``.

Implements:

* Blocked Householder bidiagonalization (``DGEBRD``/``ZGEBRD``, ``NB = 32``)
  with Level-3 ``GEMM`` trailing updates;
* Chan's R-SVD tall-matrix preconditioner (``M >= 1.6 N``) using blocked QR;
* Real bidiagonal SVD via Demmel-Kahan implicit zero-shift QR (``DBDSQR``)
  and Gu-Eisenstat divide-and-conquer (``DBDSDC``) with shifted-coordinate
  secular root finding and Level-3 ``GEMM`` merges;
* Blocked compact-WY back-transformation via ``ormqr_left_real`` /
  ``unmqr_left_complex``;
* Public ``svd``, ``svdvals``, ``pinv``, ``lstsq``, and ``matrix_rank``, plus
  internal ``_cond_svdvals`` for ``cond`` in ``_norms.mojo``.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.math import abs, sqrt
from std.memory import Pointer
from std.sys import size_of

from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.iteration import shape_size, try_broadcast_shapes
from mojito.linalg._blas_level3 import (
    gemm_complex,
    gemm_real,
    nrm2_complex,
    nrm2_real,
    scal_complex,
    scal_real,
)
from mojito.linalg._common import (
    EPS_F32,
    EPS_F64,
    INF_F64,
    NAN_F64,
    OP_H,
    OP_N,
    OP_T,
    SAFMIN_F64,
    IntScratch,
    LstsqResult,
    SVDResult,
    ScratchBuf,
    advance_odometer,
    array_all_finite,
    assert_2d,
    assert_stacked_2d,
    assert_stacked_square,
    batch_strides,
    cast_work,
    cdiv,
    common_type_1,
    common_type_2,
    copy_mat_in_complex,
    copy_mat_in_real,
    copy_mat_out_complex,
    copy_mat_out_real,
    dlapy2,
    empty_result,
    is_complex_code,
    is_empty_2d,
    is_finite_f64,
    is_inexact_code,
    is_nan_f64,
    libm_copysign,
    linalg_error,
    offset_at,
    prefix_shape,
    prefix_strides,
    ptr_all_finite,
    raise_lstsq_nonconvergence,
    raise_svd_nonconvergence,
    real_type_code,
    shape_of,
    sort_asc_with_perm,
    sort_desc_with_perm,
    strides_of,
    value_error,
)
from mojito.linalg._eig import eigh, eigvalsh
from mojito.linalg._qr import (
    geqrf_complex,
    geqrf_real,
    larfg_complex,
    larfg_real,
    ormqr_left_real,
    unmqr_left_complex,
)
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)


comptime _BRD_NB: Int = 32
comptime _BDSDC_CUTOFF: Int = 32


# ---------------------------------------------------------------------------
# Givens rotations, AVX2 row rotation & exact 2x2 SVD (DLARTG / DLASV2)
# ---------------------------------------------------------------------------


@always_inline
def _dlartg(f: Float64, g: Float64) -> Tuple[Float64, Float64, Float64]:
    """Construct Givens rotation ``(c, s, r)`` with ``c*f + s*g = r``, ``-s*f + c*g = 0``.
    """
    if g == 0.0:
        return (1.0, 0.0, f)
    if f == 0.0:
        if g >= 0.0:
            return (0.0, 1.0, g)
        return (0.0, -1.0, -g)
    var r = dlapy2(f, g)
    if f < 0.0:
        r = -r
    return (f / r, g / r, r)


@always_inline
def _rot_rows_f64(
    n: Int,
    r0: Pointer[Float64, MutUntrackedOrigin],
    r1: Pointer[Float64, MutUntrackedOrigin],
    c: Float64,
    s: Float64,
):
    """Apply ``[r0; r1] <- [[c, s], [-s, c]] [r0; r1]`` with AVX2 FMA."""
    var vc = SIMD[DType.float64, 4](c)
    var vs = SIMD[DType.float64, 4](s)
    var vms = SIMD[DType.float64, 4](-s)
    var j = 0
    while j + 4 <= n:
        var x = r0.unsafe_load[width=4](j)
        var y = r1.unsafe_load[width=4](j)
        r0.unsafe_store[width=4](j, vc.fma(x, vs * y))
        r1.unsafe_store[width=4](j, vms.fma(x, vc * y))
        j += 4
    while j < n:
        var x = r0.unsafe_load(j)
        var y = r1.unsafe_load(j)
        r0.unsafe_store(j, c * x + s * y)
        r1.unsafe_store(j, -s * x + c * y)
        j += 1


def _dlasv2(
    f_in: Float64, g_in: Float64, h_in: Float64
) -> Tuple[Float64, Float64, Float64, Float64, Float64, Float64]:
    """Exact SVD of 2x2 upper triangular ``[[f, g], [0, h]]`` (LAPACK ``DLASV2``).

    Returns ``(ssmin, ssmax, snr, csr, snl, csl)`` such that
    ``[[csl, snl], [-snl, csl]] * [[f, g], [0, h]] * [[csr, -snr], [snr, csr]]
    = [[ssmax, 0], [0, ssmin]]``.
    """
    var ft = f_in
    var fa = abs(ft)
    var ht = h_in
    var ha = abs(ht)
    var pmax = 1
    var swap = ha > fa
    if swap:
        pmax = 3
        var tmp = ft
        ft = ht
        ht = tmp
        tmp = fa
        fa = ha
        ha = tmp
    var gt = g_in
    var ga = abs(gt)
    var ssmin: Float64
    var ssmax: Float64
    var clt: Float64
    var slt: Float64
    var crt: Float64
    var srt: Float64
    if ga == 0.0:
        ssmin = ha
        ssmax = fa
        clt = 1.0
        crt = 1.0
        slt = 0.0
        srt = 0.0
    else:
        var gasmal = True
        if ga > fa:
            pmax = 2
            if (fa / ga) < EPS_F64:
                gasmal = False
                ssmax = ga
                if ha > 1.0:
                    ssmin = fa / (ga / ha)
                else:
                    ssmin = (fa / ga) * ha
                clt = 1.0
                slt = ht / gt
                srt = 1.0
                crt = ft / gt
            else:
                ssmin = 0.0
                ssmax = 0.0
                clt = 1.0
                slt = 0.0
                crt = 1.0
                srt = 0.0
        else:
            ssmin = 0.0
            ssmax = 0.0
            clt = 1.0
            slt = 0.0
            crt = 1.0
            srt = 0.0
        if gasmal:
            var d = fa - ha
            var l = 1.0 if d == fa else (d / fa)
            var m = gt / ft
            var t = 2.0 - l
            var mm = m * m
            var tt = t * t
            var s = sqrt(tt + mm)
            var r = abs(m) if l == 0.0 else sqrt(l * l + mm)
            var a = 0.5 * (s + r)
            ssmin = ha / a
            ssmax = fa * a
            if mm == 0.0:
                if l == 0.0:
                    t = libm_copysign(2.0, ft) * libm_copysign(1.0, gt)
                else:
                    t = gt / libm_copysign(d, ft) + m / t
            else:
                t = (m / (s + t) + m / (r + l)) * (1.0 + a)
            l = sqrt(t * t + 4.0)
            crt = 2.0 / l
            srt = t / l
            clt = (crt + srt * m) / a
            slt = (ht / ft) * srt / a
    var csl: Float64
    var snl: Float64
    var csr: Float64
    var snr: Float64
    if swap:
        csl = srt
        snl = crt
        csr = slt
        snr = clt
    else:
        csl = clt
        snl = slt
        csr = crt
        snr = srt
    var tsign: Float64
    if pmax == 1:
        tsign = (
            libm_copysign(1.0, csr)
            * libm_copysign(1.0, csl)
            * libm_copysign(1.0, f_in)
        )
    elif pmax == 2:
        tsign = (
            libm_copysign(1.0, snr)
            * libm_copysign(1.0, csl)
            * libm_copysign(1.0, g_in)
        )
    else:
        tsign = (
            libm_copysign(1.0, snr)
            * libm_copysign(1.0, snl)
            * libm_copysign(1.0, h_in)
        )
    ssmax = libm_copysign(ssmax, tsign)
    ssmin = libm_copysign(
        ssmin, tsign * libm_copysign(1.0, f_in) * libm_copysign(1.0, h_in)
    )
    return (ssmin, ssmax, snr, csr, snl, csl)


def _dlas2_sv(f: Float64, g: Float64, h: Float64) -> Tuple[Float64, Float64]:
    """Compute singular values ``(ssmin, ssmax)`` of 2x2 upper bidiagonal (LAPACK ``DLAS2``).
    """
    var fa = abs(f)
    var ga = abs(g)
    var ha = abs(h)
    var fhmn = fa if fa < ha else ha
    var fhmx = fa if fa >= ha else ha
    if fhmn == 0.0:
        if fhmx == 0.0:
            return (0.0, ga)
        var r = fhmx if fhmx >= ga else ga
        var q = ga if fhmx >= ga else fhmx
        return (0.0, r * sqrt(1.0 + (q / r) * (q / r)))
    if ga < fhmx:
        var as_ = 1.0 + fhmn / fhmx
        var at = (fhmx - fhmn) / fhmx
        var au = (ga / fhmx) * (ga / fhmx)
        var c = 2.0 / (sqrt(as_ * as_ + au) + sqrt(at * at + au))
        return (fhmn * c, fhmx / c)
    var au = fhmx / ga
    if au == 0.0:
        return ((fhmn * fhmx) / ga, ga)
    var as_ = 1.0 + fhmn / fhmx
    var at = (fhmx - fhmn) / fhmx
    var c = 1.0 / (
        sqrt(1.0 + (as_ * au) * (as_ * au)) + sqrt(1.0 + (at * au) * (at * au))
    )
    return ((fhmn * c) * au * 2.0, ga / (2.0 * c))


# ---------------------------------------------------------------------------
# Stage 2A: Real Bidiagonal SVD via Demmel-Kahan Implicit QR (DBDSQR)
# ---------------------------------------------------------------------------


def _dbdsqr(
    n: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    compute_uv: Bool,
    ut: Pointer[Float64, MutUntrackedOrigin],
    vt: Pointer[Float64, MutUntrackedOrigin],
    sort_desc: Bool,
) raises:
    """Compute SVD of ``n x n`` real upper bidiagonal ``B = U * diag(d) * V^T``.

    When ``compute_uv=True``, ``ut`` (``U^T``) and ``vt`` (``V^T``) are stored
    row-major (each row is a singular vector) and initialized to ``I_n`` before
    entry (or updated in place).
    """
    if n <= 0:
        return
    if n == 1:
        var d0 = d.unsafe_load(0)
        if d0 < 0.0:
            d.unsafe_store(0, -d0)
            if compute_uv:
                for col in range(n):
                    ut.unsafe_store(col, -ut.unsafe_load(col))
        return

    var tol = 10.0 * EPS_F64
    var smax: Float64 = 0.0
    for i in range(n):
        var ad = abs(d.unsafe_load(i))
        if ad > smax:
            smax = ad
    for i in range(n - 1):
        var ae = abs(e.unsafe_load(i))
        if ae > smax:
            smax = ae
    if smax == 0.0:
        return

    var thresh = tol * smax
    var maxit = 6 * n * n
    if maxit < 200:
        maxit = 200
    var iter_cnt = 0
    var oldll = -1
    var oldm = -1
    var idir = 1
    var m = n - 1

    while m > 0:
        # Check trailing superdiagonal deflation
        while m > 0:
            var em = abs(e.unsafe_load(m - 1))
            var dm1 = abs(d.unsafe_load(m - 1))
            var dm = abs(d.unsafe_load(m))
            if em <= tol * (dm1 + dm) or em <= thresh * EPS_F64:
                e.unsafe_store(m - 1, 0.0)
                m -= 1
            else:
                break
        if m == 0:
            break

        # Find start ll of current unreduced sub-block [ll..m]
        var ll = m - 1
        while ll > 0:
            var el = abs(e.unsafe_load(ll - 1))
            var dl1 = abs(d.unsafe_load(ll - 1))
            var dl = abs(d.unsafe_load(ll))
            if el <= tol * (dl1 + dl) or el <= thresh * EPS_F64:
                e.unsafe_store(ll - 1, 0.0)
                break
            ll -= 1

        # Exact 2x2 block solve via DLASV2
        if ll == m - 1:
            var sv2 = _dlasv2(
                d.unsafe_load(ll), e.unsafe_load(ll), d.unsafe_load(m)
            )
            d.unsafe_store(ll, sv2[1])
            d.unsafe_store(m, sv2[0])
            e.unsafe_store(ll, 0.0)
            if compute_uv:
                var snr = sv2[2]
                var csr = sv2[3]
                var snl = sv2[4]
                var csl = sv2[5]
                _rot_rows_f64(
                    n,
                    ut.unsafe_offset(ll * n),
                    ut.unsafe_offset(m * n),
                    csl,
                    snl,
                )
                _rot_rows_f64(
                    n,
                    vt.unsafe_offset(ll * n),
                    vt.unsafe_offset(m * n),
                    csr,
                    snr,
                )
            m -= 2
            continue

        # Check for zero diagonal inside [ll..m-1] -> chase e[k] out right
        var split_zero = False
        for k in range(ll, m):
            if abs(d.unsafe_load(k)) <= thresh * EPS_F64:
                d.unsafe_store(k, 0.0)
                var f = e.unsafe_load(k)
                e.unsafe_store(k, 0.0)
                for j in range(k + 1, m + 1):
                    var g = d.unsafe_load(j)
                    var rot = _dlartg(g, f)
                    var cs = rot[0]
                    var sn = rot[1]
                    d.unsafe_store(j, rot[2])
                    if j < m:
                        var ej = e.unsafe_load(j)
                        f = -sn * ej
                        e.unsafe_store(j, cs * ej)
                    if compute_uv:
                        # Left rotation on rows (k, j) of B -> rows (k, j) of U^T
                        # Wait: left mult by [[cs, -sn], [sn, cs]] on (j, k) ->
                        # row j_new = cs*row j + sn*row k, row k_new = -sn*row j + cs*row k
                        _rot_rows_f64(
                            n,
                            ut.unsafe_offset(j * n),
                            ut.unsafe_offset(k * n),
                            cs,
                            sn,
                        )
                split_zero = True
                break
        if split_zero:
            continue

        # Check for zero last diagonal d[m] -> chase e[m-1] up to row ll
        if abs(d.unsafe_load(m)) <= thresh * EPS_F64:
            d.unsafe_store(m, 0.0)
            var f = e.unsafe_load(m - 1)
            e.unsafe_store(m - 1, 0.0)
            var j = m - 1
            while j >= ll:
                var g = d.unsafe_load(j)
                var rot = _dlartg(g, f)
                var cs = rot[0]
                var sn = rot[1]
                d.unsafe_store(j, rot[2])
                if j > ll:
                    var ejm1 = e.unsafe_load(j - 1)
                    f = -sn * ejm1
                    e.unsafe_store(j - 1, cs * ejm1)
                if compute_uv:
                    _rot_rows_f64(
                        n,
                        vt.unsafe_offset(j * n),
                        vt.unsafe_offset(m * n),
                        cs,
                        sn,
                    )
                j -= 1
            m -= 1
            continue

        if iter_cnt >= maxit:
            raise_svd_nonconvergence()
        iter_cnt += 1

        # Choose sweep direction when entering a new sub-block
        if ll > oldm or m < oldll:
            if abs(d.unsafe_load(ll)) >= abs(d.unsafe_load(m)):
                idir = 1
            else:
                idir = 2
        oldll = ll
        oldm = m

        # Compute Wilkinson shift (or zero shift for high relative accuracy)
        var sminl = abs(d.unsafe_load(ll))
        var smaxb = sminl
        for k in range(ll + 1, m + 1):
            var ad = abs(d.unsafe_load(k))
            if ad < sminl:
                sminl = ad
            if ad > smaxb:
                smaxb = ad
        for k in range(ll, m):
            var ae = abs(e.unsafe_load(k))
            if ae > smaxb:
                smaxb = ae

        var shift: Float64
        var sll: Float64
        if idir == 1:
            sll = abs(d.unsafe_load(ll))
            var sv = _dlas2_sv(
                d.unsafe_load(m - 1), e.unsafe_load(m - 1), d.unsafe_load(m)
            )
            shift = sv[0]
        else:
            sll = abs(d.unsafe_load(m))
            var sv = _dlas2_sv(
                d.unsafe_load(ll), e.unsafe_load(ll), d.unsafe_load(ll + 1)
            )
            shift = sv[0]

        if sll > 0.0:
            if (shift / sll) * (shift / sll) < EPS_F64:
                shift = 0.0
        if Float64(n) * tol * (sminl / smaxb) <= EPS_F64:
            shift = 0.0

        if idir == 1:
            # Forward chase: top (ll) -> bottom (m)
            if shift == 0.0:
                # Demmel-Kahan zero-shift QR step
                var oldcs = 1.0
                var oldsn = 0.0
                var cs = 1.0
                for k in range(ll, m):
                    var rot1 = _dlartg(d.unsafe_load(k) * cs, e.unsafe_load(k))
                    cs = rot1[0]
                    var sn = rot1[1]
                    var r = rot1[2]
                    if k > ll:
                        e.unsafe_store(k - 1, oldsn * r)
                    var rot2 = _dlartg(oldcs * r, d.unsafe_load(k + 1) * sn)
                    oldcs = rot2[0]
                    oldsn = rot2[1]
                    d.unsafe_store(k, rot2[2])
                    if compute_uv:
                        _rot_rows_f64(
                            n,
                            vt.unsafe_offset(k * n),
                            vt.unsafe_offset((k + 1) * n),
                            cs,
                            sn,
                        )
                        _rot_rows_f64(
                            n,
                            ut.unsafe_offset(k * n),
                            ut.unsafe_offset((k + 1) * n),
                            oldcs,
                            oldsn,
                        )
                var h = d.unsafe_load(m) * cs
                d.unsafe_store(m, h * oldcs)
                e.unsafe_store(m - 1, h * oldsn)
            else:
                # Golub-Kahan Wilkinson-shifted QR step (forward)
                var f = (abs(d.unsafe_load(ll)) - shift) * (
                    libm_copysign(1.0, d.unsafe_load(ll))
                    + shift / d.unsafe_load(ll)
                )
                var g = e.unsafe_load(ll)
                for k in range(ll, m):
                    var rot1 = _dlartg(f, g)
                    var cosr = rot1[0]
                    var sinr = rot1[1]
                    if k > ll:
                        e.unsafe_store(k - 1, rot1[2])
                    var dk = d.unsafe_load(k)
                    var ek = e.unsafe_load(k)
                    var dk1 = d.unsafe_load(k + 1)
                    f = cosr * dk + sinr * ek
                    ek = cosr * ek - sinr * dk
                    g = sinr * dk1
                    dk1 = cosr * dk1
                    var rot2 = _dlartg(f, g)
                    var cosl = rot2[0]
                    var sinl = rot2[1]
                    d.unsafe_store(k, rot2[2])
                    f = cosl * ek + sinl * dk1
                    d.unsafe_store(k + 1, cosl * dk1 - sinl * ek)
                    if k < m - 1:
                        var ek1 = e.unsafe_load(k + 1)
                        g = sinl * ek1
                        e.unsafe_store(k + 1, cosl * ek1)
                    if compute_uv:
                        _rot_rows_f64(
                            n,
                            vt.unsafe_offset(k * n),
                            vt.unsafe_offset((k + 1) * n),
                            cosr,
                            sinr,
                        )
                        _rot_rows_f64(
                            n,
                            ut.unsafe_offset(k * n),
                            ut.unsafe_offset((k + 1) * n),
                            cosl,
                            sinl,
                        )
                e.unsafe_store(m - 1, f)
        else:
            # Backward chase: bottom (m) -> top (ll)
            if shift == 0.0:
                var oldcs = 1.0
                var oldsn = 0.0
                var cs = 1.0
                var k = m
                while k > ll:
                    var rot1 = _dlartg(
                        d.unsafe_load(k) * cs, e.unsafe_load(k - 1)
                    )
                    cs = rot1[0]
                    var sn = rot1[1]
                    var r = rot1[2]
                    if k < m:
                        e.unsafe_store(k, oldsn * r)
                    var rot2 = _dlartg(oldcs * r, d.unsafe_load(k - 1) * sn)
                    oldcs = rot2[0]
                    oldsn = rot2[1]
                    d.unsafe_store(k, rot2[2])
                    if compute_uv:
                        _rot_rows_f64(
                            n,
                            ut.unsafe_offset(k * n),
                            ut.unsafe_offset((k - 1) * n),
                            cs,
                            sn,
                        )
                        _rot_rows_f64(
                            n,
                            vt.unsafe_offset(k * n),
                            vt.unsafe_offset((k - 1) * n),
                            oldcs,
                            oldsn,
                        )
                    k -= 1
                var h = d.unsafe_load(ll) * cs
                d.unsafe_store(ll, h * oldcs)
                e.unsafe_store(ll, h * oldsn)
            else:
                var f = (abs(d.unsafe_load(m)) - shift) * (
                    libm_copysign(1.0, d.unsafe_load(m))
                    + shift / d.unsafe_load(m)
                )
                var g = e.unsafe_load(m - 1)
                var k = m
                while k > ll:
                    var rot1 = _dlartg(f, g)
                    var cosl = rot1[0]
                    var sinl = rot1[1]
                    if k < m:
                        e.unsafe_store(k, rot1[2])
                    var dk = d.unsafe_load(k)
                    var ekm1 = e.unsafe_load(k - 1)
                    var dkm1 = d.unsafe_load(k - 1)
                    f = cosl * dk + sinl * ekm1
                    ekm1 = cosl * ekm1 - sinl * dk
                    g = sinl * dkm1
                    dkm1 = cosl * dkm1
                    var rot2 = _dlartg(f, g)
                    var cosr = rot2[0]
                    var sinr = rot2[1]
                    d.unsafe_store(k, rot2[2])
                    f = cosr * ekm1 + sinr * dkm1
                    d.unsafe_store(k - 1, cosr * dkm1 - sinr * ekm1)
                    if k > ll + 1:
                        var ekm2 = e.unsafe_load(k - 2)
                        g = sinr * ekm2
                        e.unsafe_store(k - 2, cosr * ekm2)
                    if compute_uv:
                        _rot_rows_f64(
                            n,
                            ut.unsafe_offset(k * n),
                            ut.unsafe_offset((k - 1) * n),
                            cosl,
                            sinl,
                        )
                        _rot_rows_f64(
                            n,
                            vt.unsafe_offset(k * n),
                            vt.unsafe_offset((k - 1) * n),
                            cosr,
                            sinr,
                        )
                    k -= 1
                e.unsafe_store(ll, f)

    # Make all singular values non-negative
    for i in range(n):
        var di = d.unsafe_load(i)
        if di < 0.0:
            d.unsafe_store(i, -di)
            if compute_uv:
                var row = ut.unsafe_offset(i * n)
                for j in range(n):
                    row.unsafe_store(j, -row.unsafe_load(j))

    if sort_desc:
        var perm = IntScratch(n)
        var d_copy = ScratchBuf[DType.float64](n)
        for i in range(n):
            d_copy.ptr.unsafe_store(i, d.unsafe_load(i))
            perm.ptr.unsafe_store(i, i)
        sort_desc_with_perm(d_copy.ptr, perm.ptr, n)
        for i in range(n):
            d.unsafe_store(i, d_copy.ptr.unsafe_load(i))
        if compute_uv:
            var ut_tmp = ScratchBuf[DType.float64](n * n)
            var vt_tmp = ScratchBuf[DType.float64](n * n)
            for i in range(n):
                var src = perm.ptr.unsafe_load(i)
                for j in range(n):
                    ut_tmp.ptr.unsafe_store(
                        i * n + j, ut.unsafe_load(src * n + j)
                    )
                    vt_tmp.ptr.unsafe_store(
                        i * n + j, vt.unsafe_load(src * n + j)
                    )
            for idx in range(n * n):
                ut.unsafe_store(idx, ut_tmp.ptr.unsafe_load(idx))
                vt.unsafe_store(idx, vt_tmp.ptr.unsafe_load(idx))
            _ = ut_tmp.count
            _ = vt_tmp.count
        _ = perm.count
        _ = d_copy.count


# ---------------------------------------------------------------------------
# Stage 2B: Gu-Eisenstat Bidiagonal Divide-and-Conquer (DBDSDC / DLASD4)
# ---------------------------------------------------------------------------


def _dlasd4_root(
    k: Int,
    idx: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    z2: Pointer[Float64, MutUntrackedOrigin],
    z_norm: Float64,
    delta_out: Pointer[Float64, MutUntrackedOrigin],
) -> Float64:
    """Solve broken-arrow secular root ``sigma_idx`` in shifted coordinates.

    Solves ``f(sigma) = 1 + sum_j z2[j] / ((d[j] - sigma)*(d[j] + sigma)) = 0``
    and writes high-accuracy ``delta_out[j] = d[j] - sigma`` for all ``j``.
    """
    var is_last = idx == k - 1
    var pole_d: Float64
    var dir_sign: Float64  # +1: sigma = pole_d + eta; -1: sigma = pole_d - eta
    var eta_lo: Float64
    var eta_hi: Float64
    var eta: Float64

    if is_last:
        pole_d = d.unsafe_load(k - 1)
        dir_sign = 1.0
        eta_lo = 0.0
        eta_hi = z_norm * 1.0001 + 1e-12
        # Quick analytic 2-pole upper-bound start
        eta = 0.5 * z_norm
        if eta <= 0.0:
            eta = 0.5 * eta_hi
    else:
        var di = d.unsafe_load(idx)
        var di1 = d.unsafe_load(idx + 1)
        var mid = 0.5 * (di + di1)
        var f_mid: Float64 = 1.0
        for j in range(k):
            var dj = d.unsafe_load(j)
            f_mid += z2.unsafe_load(j) / ((dj - mid) * (dj + mid))
        var half = 0.5 * (di1 - di)
        if f_mid >= 0.0:
            # f is increasing from -inf at di to +inf at di1 -> root in (di, mid]
            pole_d = di
            dir_sign = 1.0
            eta_lo = 0.0
            eta_hi = half
            eta = 0.5 * half
        else:
            # Root is in [mid, di1): sigma = di1 - eta, eta in (0, half]
            pole_d = di1
            dir_sign = -1.0
            eta_lo = 0.0
            eta_hi = half
            eta = 0.5 * half

    # Safeguarded Newton-bisection in shifted coordinate eta
    # Note: df/dsigma = sum_j 2*sigma*z2[j] / (dj^2 - sigma^2)^2 > 0
    # So df/deta = dir_sign * df/dsigma has sign == dir_sign!
    var eps_tol = 4.0 * EPS_F64
    for _ in range(100):
        var sigma = pole_d + dir_sign * eta
        var f_val: Float64 = 1.0
        var df_dsigma: Float64 = 0.0
        var err_bound: Float64 = 1.0
        for j in range(k):
            var dj = d.unsafe_load(j)
            var diff = (dj - pole_d) - dir_sign * eta
            var sum_d = dj + sigma
            var denom = diff * sum_d
            var term = z2.unsafe_load(j) / denom
            f_val += term
            err_bound += abs(term)
            df_dsigma += (2.0 * sigma * term) / denom
        var df_deta = dir_sign * df_dsigma
        # Update strict bracket
        if dir_sign > 0.0:
            # f increases with eta
            if f_val < 0.0:
                if eta > eta_lo:
                    eta_lo = eta
            else:
                if eta < eta_hi:
                    eta_hi = eta
        else:
            # f decreases with eta
            if f_val > 0.0:
                if eta > eta_lo:
                    eta_lo = eta
            else:
                if eta < eta_hi:
                    eta_hi = eta

        if abs(f_val) <= eps_tol * err_bound:
            break
        if (eta_hi - eta_lo) <= 4.0 * EPS_F64 * (
            eta if eta > 1e-300 else 1e-300
        ):
            eta = 0.5 * (eta_lo + eta_hi)
            break

        var step = f_val / df_deta if df_deta != 0.0 else 0.0
        var cand = eta - step
        if cand > eta_lo and cand < eta_hi:
            eta = cand
            if abs(step) <= 2.0 * EPS_F64 * (eta if eta > 1e-300 else 1e-300):
                break
        else:
            eta = 0.5 * (eta_lo + eta_hi)

    var sigma = pole_d + dir_sign * eta
    for j in range(k):
        var dj = d.unsafe_load(j)
        delta_out.unsafe_store(j, (dj - pole_d) - dir_sign * eta)
    return sigma


def _solve_broken_arrow(
    n: Int,
    d_in: Pointer[Float64, MutUntrackedOrigin],
    z_in: Pointer[Float64, MutUntrackedOrigin],
    u_out: Pointer[Float64, MutUntrackedOrigin],
    s_out: Pointer[Float64, MutUntrackedOrigin],
    v_out: Pointer[Float64, MutUntrackedOrigin],
):
    """Solve ``n x n`` broken-arrow SVD ``M = U_M * diag(S) * V_M^T`` with ``S`` ascending.

    ``d_in[0]`` must be ``0.0`` and ``d_in[1..n-1] >= 0``.
    """
    if n <= 0:
        return
    if n == 1:
        var z0 = z_in.unsafe_load(0)
        s_out.unsafe_store(0, abs(z0))
        u_out.unsafe_store(0, 1.0)
        v_out.unsafe_store(0, -1.0 if z0 < 0.0 else 1.0)
        return

    # 1. Scale by orgnrm to avoid overflow/underflow
    var orgnrm: Float64 = 0.0
    for i in range(n):
        var ad = abs(d_in.unsafe_load(i))
        var az = abs(z_in.unsafe_load(i))
        if ad > orgnrm:
            orgnrm = ad
        if az > orgnrm:
            orgnrm = az
    if orgnrm == 0.0:
        for i in range(n):
            s_out.unsafe_store(i, 0.0)
            for j in range(n):
                var v = 1.0 if i == j else 0.0
                u_out.unsafe_store(i * n + j, v)
                v_out.unsafe_store(i * n + j, v)
        return

    var inv_nrm = 1.0 / orgnrm
    # 2. Sort indices 1..n-1 ascending by d, keeping index 0 at position 0
    var d_sorted = ScratchBuf[DType.float64](n)
    var z_sorted = ScratchBuf[DType.float64](n)
    var perm = IntScratch(n)
    d_sorted.ptr.unsafe_store(0, 0.0)
    z_sorted.ptr.unsafe_store(0, z_in.unsafe_load(0) * inv_nrm)
    perm.ptr.unsafe_store(0, 0)
    if n > 1:
        var d_sub = ScratchBuf[DType.float64](n - 1)
        var p_sub = IntScratch(n - 1)
        for i in range(n - 1):
            d_sub.ptr.unsafe_store(i, abs(d_in.unsafe_load(i + 1)) * inv_nrm)
            p_sub.ptr.unsafe_store(i, i + 1)
        sort_asc_with_perm(d_sub.ptr, p_sub.ptr, n - 1)
        for i in range(n - 1):
            var src = p_sub.ptr.unsafe_load(i) + 1
            d_sorted.ptr.unsafe_store(i + 1, d_sub.ptr.unsafe_load(i))
            z_sorted.ptr.unsafe_store(i + 1, z_in.unsafe_load(src) * inv_nrm)
            perm.ptr.unsafe_store(i + 1, src)
        _ = d_sub.count
        _ = p_sub.count

    # 3. Deflation (zero z_i or close d_i, d_j)
    var tol = 8.0 * EPS_F64
    var active_idx = IntScratch(n)
    var defl_idx = IntScratch(n)
    var giv_a = IntScratch(n)
    var giv_b = IntScratch(n)
    var giv_both = IntScratch(n)  # 1 if both U and V rotated, 0 if V only
    var giv_c = ScratchBuf[DType.float64](n)
    var giv_s = ScratchBuf[DType.float64](n)
    var n_giv = 0
    var k = 1
    var n_defl = 0
    active_idx.ptr.unsafe_store(0, 0)

    for j in range(1, n):
        var zj = z_sorted.ptr.unsafe_load(j)
        var dj = d_sorted.ptr.unsafe_load(j)
        if abs(zj) <= tol:
            defl_idx.ptr.unsafe_store(n_defl, j)
            n_defl += 1
        else:
            var prev = active_idx.ptr.unsafe_load(k - 1)
            var dprev = d_sorted.ptr.unsafe_load(prev)
            if abs(dj - dprev) <= tol:
                # Merge j into prev via Givens rotation zeroing z[j]
                var zp = z_sorted.ptr.unsafe_load(prev)
                var rot = _dlartg(zp, zj)
                z_sorted.ptr.unsafe_store(prev, rot[2])
                z_sorted.ptr.unsafe_store(j, 0.0)
                giv_a.ptr.unsafe_store(n_giv, prev)
                giv_b.ptr.unsafe_store(n_giv, j)
                giv_both.ptr.unsafe_store(n_giv, 0 if prev == 0 else 1)
                giv_c.ptr.unsafe_store(n_giv, rot[0])
                giv_s.ptr.unsafe_store(n_giv, rot[1])
                n_giv += 1
                defl_idx.ptr.unsafe_store(n_defl, j)
                n_defl += 1
            else:
                active_idx.ptr.unsafe_store(k, j)
                k += 1

    # Build dense U_sorted (n x n) and V_sorted (n x n) in sorted basis
    var u_s = ScratchBuf[DType.float64](n * n, zero=True)
    var v_s = ScratchBuf[DType.float64](n * n, zero=True)
    var s_raw = ScratchBuf[DType.float64](n)

    if k == 1:
        # Only index 0 is active -> 1x1 block [z_sorted[0]]
        var z0 = z_sorted.ptr.unsafe_load(0)
        s_raw.ptr.unsafe_store(0, abs(z0))
        u_s.ptr.unsafe_store(0, 1.0)
        v_s.ptr.unsafe_store(0, -1.0 if z0 < 0.0 else 1.0)
    else:
        # Active secular problem of size k >= 2
        var dk = ScratchBuf[DType.float64](k)
        var zk = ScratchBuf[DType.float64](k)
        var zk2 = ScratchBuf[DType.float64](k)
        var z0 = z_sorted.ptr.unsafe_load(0)
        if abs(z0) <= tol:
            z0 = tol
        dk.ptr.unsafe_store(0, 0.0)
        zk.ptr.unsafe_store(0, z0)
        zk2.ptr.unsafe_store(0, z0 * z0)
        var z_ssq = z0 * z0
        for i in range(1, k):
            var src = active_idx.ptr.unsafe_load(i)
            var dval = d_sorted.ptr.unsafe_load(src)
            var zval = z_sorted.ptr.unsafe_load(src)
            dk.ptr.unsafe_store(i, dval)
            zk.ptr.unsafe_store(i, zval)
            zk2.ptr.unsafe_store(i, zval * zval)
            z_ssq += zval * zval
        var z_norm = sqrt(z_ssq)

        # Solve all k secular roots + record exact delta[j * k + i] = dk[i] - sig[j]
        var sig = ScratchBuf[DType.float64](k)
        var deltas = ScratchBuf[DType.float64](k * k)
        for j in range(k):
            var sj = _dlasd4_root(
                k, j, dk.ptr, zk2.ptr, z_norm, deltas.ptr.unsafe_offset(j * k)
            )
            sig.ptr.unsafe_store(j, sj)
            s_raw.ptr.unsafe_store(j, sj)

        # Gu-Eisenstat Lowner weight reconstruction: z_hat[i]
        var zhat = ScratchBuf[DType.float64](k)
        for i in range(k):
            var di = dk.ptr.unsafe_load(i)
            var prod: Float64 = 1.0
            for j in range(k):
                # numerator: (sig[j] - di)*(sig[j] + di) = -deltas[j*k + i]*(sig[j] + di)
                var num = -deltas.ptr.unsafe_load(j * k + i) * (
                    sig.ptr.unsafe_load(j) + di
                )
                if j != i:
                    var dj = dk.ptr.unsafe_load(j)
                    var den = (dj - di) * (dj + di)
                    prod *= num / den
                else:
                    prod *= num
            var z_abs = sqrt(prod) if prod > 0.0 else 0.0
            zhat.ptr.unsafe_store(
                i, libm_copysign(z_abs, zk.ptr.unsafe_load(i))
            )

        # Construct orthogonal left (U_k) and right (V_k) singular vectors
        var u_col = ScratchBuf[DType.float64](k)
        var v_col = ScratchBuf[DType.float64](k)
        for j in range(k):
            var sj = sig.ptr.unsafe_load(j)
            var drow = deltas.ptr.unsafe_offset(j * k)
            # U column j: u[0] = -1, u[i] = dk[i] * zhat[i] / (delta[i] * (dk[i] + sj))
            u_col.ptr.unsafe_store(0, -1.0)
            for i in range(1, k):
                var di = dk.ptr.unsafe_load(i)
                var denom = drow.unsafe_load(i) * (di + sj)
                u_col.ptr.unsafe_store(
                    i, (di * zhat.ptr.unsafe_load(i)) / denom
                )
            var unrm = nrm2_real[DType.float64](k, u_col.ptr, 1)
            var inv_u = 1.0 / unrm if unrm > 0.0 else 1.0
            for i in range(k):
                var r = active_idx.ptr.unsafe_load(i)
                u_s.ptr.unsafe_store(
                    r * n + j, u_col.ptr.unsafe_load(i) * inv_u
                )

            # V column j: scale by sj to avoid 1/sj^2 overflow:
            # v[0] = -zhat[0] / sj, v[i] = sj * zhat[i] / (delta[i] * (dk[i] + sj))
            v_col.ptr.unsafe_store(0, -zhat.ptr.unsafe_load(0) / sj)
            for i in range(1, k):
                var di = dk.ptr.unsafe_load(i)
                var denom = drow.unsafe_load(i) * (di + sj)
                v_col.ptr.unsafe_store(
                    i, (sj * zhat.ptr.unsafe_load(i)) / denom
                )
            var vnrm = nrm2_real[DType.float64](k, v_col.ptr, 1)
            var inv_v = 1.0 / vnrm if vnrm > 0.0 else 1.0
            for i in range(k):
                var r = active_idx.ptr.unsafe_load(i)
                v_s.ptr.unsafe_store(
                    r * n + j, v_col.ptr.unsafe_load(i) * inv_v
                )
        _ = u_col.count
        _ = v_col.count
        _ = zhat.count
        _ = sig.count
        _ = deltas.count
        _ = dk.count
        _ = zk.count
        _ = zk2.count

    # Place deflated singular values & standard basis vectors in columns k..n-1
    for t in range(n_defl):
        var idx = defl_idx.ptr.unsafe_load(t)
        var col = k + t
        s_raw.ptr.unsafe_store(col, d_sorted.ptr.unsafe_load(idx))
        u_s.ptr.unsafe_store(idx * n + col, 1.0)
        v_s.ptr.unsafe_store(idx * n + col, 1.0)

    # Un-apply deflation Givens rotations in reverse order
    # Forward deflation multiplied cols (a, b) on the right by [[c, -s], [s, c]]
    # (so M_defl = G_U^T M G_V => M = G_U M_defl G_V^T => U = G_U U_s, V = G_V V_s)
    # Applying G = [[c, -s], [s, c]] on the left to rows (a, b) of U_s / V_s:
    # row a <- c * row a - s * row b
    # row b <- s * row a + c * row b
    # Wait: check forward deflation!
    # Forward: (zp, zj) * [[c, -s], [s, c]] = (c*zp + s*zj, -s*zp + c*zj) = (r, 0).
    # So G_V has [[c, -s], [s, c]] on rows/cols (a, b).
    # Then M_defl = G_U^T * M * G_V => M = G_U * M_defl * G_V^T = (G_U U_s) S (G_V V_s)^T.
    # Left-multiplying rows (a, b) by G = [[c, -s], [s, c]]:
    # new_a = c * old_a - s * old_b, new_b = s * old_a + c * old_b -> _rot_rows(c, -s)!
    var g_idx = n_giv - 1
    while g_idx >= 0:
        var a = giv_a.ptr.unsafe_load(g_idx)
        var b = giv_b.ptr.unsafe_load(g_idx)
        var c = giv_c.ptr.unsafe_load(g_idx)
        var s = giv_s.ptr.unsafe_load(g_idx)
        _rot_rows_f64(
            n, v_s.ptr.unsafe_offset(a * n), v_s.ptr.unsafe_offset(b * n), c, -s
        )
        if giv_both.ptr.unsafe_load(g_idx) != 0:
            _rot_rows_f64(
                n,
                u_s.ptr.unsafe_offset(a * n),
                u_s.ptr.unsafe_offset(b * n),
                c,
                -s,
            )
        g_idx -= 1

    # 4. Sort final singular values ascending and un-permute rows back to input basis
    var col_perm = IntScratch(n)
    for j in range(n):
        col_perm.ptr.unsafe_store(j, j)
    sort_asc_with_perm(s_raw.ptr, col_perm.ptr, n)
    for j in range(n):
        s_out.unsafe_store(j, s_raw.ptr.unsafe_load(j) * orgnrm)
    for r_sorted in range(n):
        var orig_row = perm.ptr.unsafe_load(r_sorted)
        var u_src = u_s.ptr.unsafe_offset(r_sorted * n)
        var v_src = v_s.ptr.unsafe_offset(r_sorted * n)
        var u_dst = u_out.unsafe_offset(orig_row * n)
        var v_dst = v_out.unsafe_offset(orig_row * n)
        for j in range(n):
            var cj = col_perm.ptr.unsafe_load(j)
            u_dst.unsafe_store(j, u_src.unsafe_load(cj))
            v_dst.unsafe_store(j, v_src.unsafe_load(cj))

    _ = col_perm.count
    _ = u_s.count
    _ = v_s.count
    _ = s_raw.count
    _ = active_idx.count
    _ = defl_idx.count
    _ = giv_a.count
    _ = giv_b.count
    _ = giv_both.count
    _ = giv_c.count
    _ = giv_s.count
    _ = d_sorted.count
    _ = z_sorted.count
    _ = perm.count


def _bdsdc_rect(
    n: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    u_out: Pointer[Float64, MutUntrackedOrigin],
    s_out: Pointer[Float64, MutUntrackedOrigin],
    v_out: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Recursive Gu-Eisenstat SVD of ``n x (n+1)`` upper bidiagonal matrix.

    Produces ``B = U * [diag(S), 0] * V^T`` where ``U`` is ``n x n``, ``S`` has
    length ``n`` (sorted ascending), and ``V`` is ``(n+1) x (n+1)`` (with column
    ``n`` holding the right null vector).
    """
    var np1 = n + 1
    if n <= _BDSDC_CUTOFF:
        # Base case: chase column n out to 0 with n right Givens rotations,
        # then run Demmel-Kahan DBDSQR on the resulting n x n square bidiagonal.
        var d_loc = ScratchBuf[DType.float64](n)
        var e_loc = ScratchBuf[DType.float64](n)
        for i in range(n):
            d_loc.ptr.unsafe_store(i, d.unsafe_load(i))
            e_loc.ptr.unsafe_store(i, e.unsafe_load(i))
        # G is (n+1) x (n+1) orthogonal initialized to I
        var g_mat = ScratchBuf[DType.float64](np1 * np1, zero=True)
        for i in range(np1):
            g_mat.ptr.unsafe_store(i * np1 + i, 1.0)
        var f = e_loc.ptr.unsafe_load(n - 1)
        e_loc.ptr.unsafe_store(n - 1, 0.0)
        var i = n - 1
        while i >= 0:
            var rot = _dlartg(d_loc.ptr.unsafe_load(i), f)
            var cs = rot[0]
            var sn = rot[1]
            d_loc.ptr.unsafe_store(i, rot[2])
            if i > 0:
                var eim1 = e_loc.ptr.unsafe_load(i - 1)
                f = -sn * eim1
                e_loc.ptr.unsafe_store(i - 1, cs * eim1)
            # Right-multiply cols (i, n) of G by [[cs, -sn], [sn, cs]]
            for row in range(np1):
                var gi = g_mat.ptr.unsafe_load(row * np1 + i)
                var gn = g_mat.ptr.unsafe_load(row * np1 + n)
                g_mat.ptr.unsafe_store(row * np1 + i, cs * gi + sn * gn)
                g_mat.ptr.unsafe_store(row * np1 + n, -sn * gi + cs * gn)
            i -= 1

        var ut_sq = ScratchBuf[DType.float64](n * n, zero=True)
        var vt_sq = ScratchBuf[DType.float64](n * n, zero=True)
        for j in range(n):
            ut_sq.ptr.unsafe_store(j * n + j, 1.0)
            vt_sq.ptr.unsafe_store(j * n + j, 1.0)
        _dbdsqr(n, d_loc.ptr, e_loc.ptr, True, ut_sq.ptr, vt_sq.ptr, False)

        # Sort ascending and write U = UT^T, V[:, :n] = G[:, :n] @ V_sq, V[:, n] = G[:, n]
        var perm = IntScratch(n)
        for j in range(n):
            perm.ptr.unsafe_store(j, j)
        sort_asc_with_perm(d_loc.ptr, perm.ptr, n)
        for j in range(n):
            s_out.unsafe_store(j, d_loc.ptr.unsafe_load(j))
        # U (n x n): col j is row perm[j] of UT
        for row in range(n):
            for j in range(n):
                var pj = perm.ptr.unsafe_load(j)
                u_out.unsafe_store(
                    row * n + j, ut_sq.ptr.unsafe_load(pj * n + row)
                )
        # V_sq_sorted (n x n): col j is row perm[j] of VT
        var vsq = ScratchBuf[DType.float64](n * n)
        for row in range(n):
            for j in range(n):
                var pj = perm.ptr.unsafe_load(j)
                vsq.ptr.unsafe_store(
                    row * n + j, vt_sq.ptr.unsafe_load(pj * n + row)
                )
        # V[:, :n] = G[:, :n] @ vsq (size (n+1) x n x n)
        gemm_real[DType.float64](
            False,
            False,
            np1,
            n,
            n,
            1.0,
            g_mat.ptr,
            np1,
            vsq.ptr,
            n,
            0.0,
            v_out,
            np1,
        )
        # Null column n = G[:, n]
        for row in range(np1):
            v_out.unsafe_store(
                row * np1 + n, g_mat.ptr.unsafe_load(row * np1 + n)
            )
        _ = vsq.count
        _ = perm.count
        _ = ut_sq.count
        _ = vt_sq.count
        _ = g_mat.count
        _ = d_loc.count
        _ = e_loc.count
        return

    # Recursive divide-and-conquer: tear out row m = n // 2
    var m = n // 2
    var n1 = m
    var n2 = n - 1 - m
    var n1p1 = n1 + 1
    var n2p1 = n2 + 1
    var alpha = d.unsafe_load(m)
    var beta = e.unsafe_load(m)

    var u1 = ScratchBuf[DType.float64](n1 * n1)
    var s1 = ScratchBuf[DType.float64](n1)
    var v1 = ScratchBuf[DType.float64](n1p1 * n1p1)
    _bdsdc_rect(n1, d, e, u1.ptr, s1.ptr, v1.ptr)

    var u2 = ScratchBuf[DType.float64](n2 * n2)
    var s2 = ScratchBuf[DType.float64](n2)
    var v2 = ScratchBuf[DType.float64](n2p1 * n2p1)
    _bdsdc_rect(
        n2,
        d.unsafe_offset(m + 1),
        e.unsafe_offset(m + 1),
        u2.ptr,
        s2.ptr,
        v2.ptr,
    )

    # Combine null columns via 1 Givens rotation
    # r1 = alpha * V1[n1, n1], r2 = beta * V2[0, n2]
    var r1 = alpha * v1.ptr.unsafe_load(n1 * n1p1 + n1)
    var r2 = beta * v2.ptr.unsafe_load(n2)
    var z0 = dlapy2(r1, r2)
    var c0 = 1.0
    var s0 = 0.0
    if z0 > 0.0:
        c0 = r1 / z0
        s0 = r2 / z0

    # Assemble n x n broken arrow (d_arr, z_arr)
    var d_arr = ScratchBuf[DType.float64](n)
    var z_arr = ScratchBuf[DType.float64](n)
    d_arr.ptr.unsafe_store(0, 0.0)
    z_arr.ptr.unsafe_store(0, z0)
    for j in range(n1):
        d_arr.ptr.unsafe_store(1 + j, s1.ptr.unsafe_load(j))
        z_arr.ptr.unsafe_store(1 + j, alpha * v1.ptr.unsafe_load(n1 * n1p1 + j))
    for j in range(n2):
        d_arr.ptr.unsafe_store(1 + n1 + j, s2.ptr.unsafe_load(j))
        z_arr.ptr.unsafe_store(1 + n1 + j, beta * v2.ptr.unsafe_load(j))

    var u_m = ScratchBuf[DType.float64](n * n)
    var v_m = ScratchBuf[DType.float64](n * n)
    _solve_broken_arrow(n, d_arr.ptr, z_arr.ptr, u_m.ptr, s_out, v_m.ptr)

    # Merge U (n x n) via Level-3 GEMM:
    # rows 0..n1-1: U1 (n1 x n1) @ U_M[1:1+n1, :] (n1 x n)
    gemm_real[DType.float64](
        False,
        False,
        n1,
        n,
        n1,
        1.0,
        u1.ptr,
        n1,
        u_m.ptr.unsafe_offset(n),
        n,
        0.0,
        u_out,
        n,
    )
    # row m: U_M[0, :]
    for j in range(n):
        u_out.unsafe_store(m * n + j, u_m.ptr.unsafe_load(j))
    # rows m+1..n-1: U2 (n2 x n2) @ U_M[1+n1:n, :] (n2 x n)
    gemm_real[DType.float64](
        False,
        False,
        n2,
        n,
        n2,
        1.0,
        u2.ptr,
        n2,
        u_m.ptr.unsafe_offset((1 + n1) * n),
        n,
        0.0,
        u_out.unsafe_offset((m + 1) * n),
        n,
    )

    # Merge V ((n+1) x (n+1)) via 2 Level-3 GEMMs:
    # Build top left factor V1_act ((n1+1) x (n1+1)): [c0 * v1_null, V1[:, :n1]]
    var v1_act = ScratchBuf[DType.float64](n1p1 * n1p1)
    for row in range(n1p1):
        v1_act.ptr.unsafe_store(
            row * n1p1, c0 * v1.ptr.unsafe_load(row * n1p1 + n1)
        )
        for col in range(n1):
            v1_act.ptr.unsafe_store(
                row * n1p1 + 1 + col, v1.ptr.unsafe_load(row * n1p1 + col)
            )
    # Top block of V[:, :n]: V1_act @ V_M[0:n1+1, :]
    gemm_real[DType.float64](
        False,
        False,
        n1p1,
        n,
        n1p1,
        1.0,
        v1_act.ptr,
        n1p1,
        v_m.ptr,
        n,
        0.0,
        v_out,
        np1,
    )

    # Build bottom left factor V2_act ((n2+1) x (n2+1)): [s0 * v2_null, V2[:, :n2]]
    # and bottom right factor V_M_bot ((n2+1) x n): [V_M[0, :]; V_M[1+n1:n, :]]
    var v2_act = ScratchBuf[DType.float64](n2p1 * n2p1)
    for row in range(n2p1):
        v2_act.ptr.unsafe_store(
            row * n2p1, s0 * v2.ptr.unsafe_load(row * n2p1 + n2)
        )
        for col in range(n2):
            v2_act.ptr.unsafe_store(
                row * n2p1 + 1 + col, v2.ptr.unsafe_load(row * n2p1 + col)
            )
    var vm_bot = ScratchBuf[DType.float64](n2p1 * n)
    for j in range(n):
        vm_bot.ptr.unsafe_store(j, v_m.ptr.unsafe_load(j))
    for row in range(n2):
        for j in range(n):
            vm_bot.ptr.unsafe_store(
                (1 + row) * n + j, v_m.ptr.unsafe_load((1 + n1 + row) * n + j)
            )
    gemm_real[DType.float64](
        False,
        False,
        n2p1,
        n,
        n2p1,
        1.0,
        v2_act.ptr,
        n2p1,
        vm_bot.ptr,
        n,
        0.0,
        v_out.unsafe_offset(n1p1 * np1),
        np1,
    )

    # New null vector in column n of V: [-s0 * v1_null; c0 * v2_null]
    for row in range(n1p1):
        v_out.unsafe_store(
            row * np1 + n, -s0 * v1.ptr.unsafe_load(row * n1p1 + n1)
        )
    for row in range(n2p1):
        v_out.unsafe_store(
            (n1p1 + row) * np1 + n, c0 * v2.ptr.unsafe_load(row * n2p1 + n2)
        )

    _ = vm_bot.count
    _ = v2_act.count
    _ = v1_act.count
    _ = u_m.count
    _ = v_m.count
    _ = d_arr.count
    _ = z_arr.count
    _ = u2.count
    _ = s2.count
    _ = v2.count
    _ = u1.count
    _ = s1.count
    _ = v1.count


def _bdsdc_square(
    n: Int,
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    u_out: Pointer[Float64, MutUntrackedOrigin],
    s_out: Pointer[Float64, MutUntrackedOrigin],
    v_out: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Compute ``B = U * diag(S) * V^T`` for square ``n x n`` upper bidiagonal ``B``.

    Outputs ``S`` sorted **descending**, ``U`` (``n x n``) and ``V`` (``n x n``).
    Uses ``DBDSQR`` for ``n <= 32`` and Gu-Eisenstat ``DBDSDC`` for ``n > 32``.
    """
    if n <= 0:
        return
    if n <= _BDSDC_CUTOFF:
        var d_loc = ScratchBuf[DType.float64](n)
        var e_loc = ScratchBuf[DType.float64](n)
        for i in range(n):
            d_loc.ptr.unsafe_store(i, d.unsafe_load(i))
            if i < n - 1:
                e_loc.ptr.unsafe_store(i, e.unsafe_load(i))
        var ut = ScratchBuf[DType.float64](n * n, zero=True)
        var vt = ScratchBuf[DType.float64](n * n, zero=True)
        for i in range(n):
            ut.ptr.unsafe_store(i * n + i, 1.0)
            vt.ptr.unsafe_store(i * n + i, 1.0)
        _dbdsqr(n, d_loc.ptr, e_loc.ptr, True, ut.ptr, vt.ptr, True)
        for i in range(n):
            s_out.unsafe_store(i, d_loc.ptr.unsafe_load(i))
            for j in range(n):
                u_out.unsafe_store(i * n + j, ut.ptr.unsafe_load(j * n + i))
                v_out.unsafe_store(i * n + j, vt.ptr.unsafe_load(j * n + i))
        _ = ut.count
        _ = vt.count
        _ = d_loc.count
        _ = e_loc.count
        return

    # Tear off last row n-1 (which has only d[n-1] at col n-1)
    # Remaining rows 0..n-2 form an (n-1) x n upper bidiagonal B_top!
    var nm1 = n - 1
    var u1 = ScratchBuf[DType.float64](nm1 * nm1)
    var s1 = ScratchBuf[DType.float64](nm1)
    var v1 = ScratchBuf[DType.float64](n * n)
    _bdsdc_rect(nm1, d, e, u1.ptr, s1.ptr, v1.ptr)

    # Assemble n x n broken arrow attaching row n-1: d[n-1] * e_{n-1}^T
    var dn = d.unsafe_load(nm1)
    var d_arr = ScratchBuf[DType.float64](n)
    var z_arr = ScratchBuf[DType.float64](n)
    d_arr.ptr.unsafe_store(0, 0.0)
    z_arr.ptr.unsafe_store(0, dn * v1.ptr.unsafe_load(nm1 * n + nm1))
    for j in range(nm1):
        d_arr.ptr.unsafe_store(1 + j, s1.ptr.unsafe_load(j))
        z_arr.ptr.unsafe_store(1 + j, dn * v1.ptr.unsafe_load(nm1 * n + j))

    var u_m = ScratchBuf[DType.float64](n * n)
    var s_asc = ScratchBuf[DType.float64](n)
    var v_m = ScratchBuf[DType.float64](n * n)
    _solve_broken_arrow(n, d_arr.ptr, z_arr.ptr, u_m.ptr, s_asc.ptr, v_m.ptr)

    # Reverse columns of U_M and V_M so singular values are descending!
    var u_m_desc = ScratchBuf[DType.float64](n * n)
    var v_m_desc = ScratchBuf[DType.float64](n * n)
    for j in range(n):
        var rev = n - 1 - j
        s_out.unsafe_store(j, s_asc.ptr.unsafe_load(rev))
        for r in range(n):
            u_m_desc.ptr.unsafe_store(
                r * n + j, u_m.ptr.unsafe_load(r * n + rev)
            )
            v_m_desc.ptr.unsafe_store(
                r * n + j, v_m.ptr.unsafe_load(r * n + rev)
            )

    # Merge U (n x n): rows 0..n-2 = U1 @ U_M_desc[1:n, :], row n-1 = U_M_desc[0, :]
    gemm_real[DType.float64](
        False,
        False,
        nm1,
        n,
        nm1,
        1.0,
        u1.ptr,
        nm1,
        u_m_desc.ptr.unsafe_offset(n),
        n,
        0.0,
        u_out,
        n,
    )
    for j in range(n):
        u_out.unsafe_store(nm1 * n + j, u_m_desc.ptr.unsafe_load(j))

    # Build V_basis (n x n) = [v1_null, V1[:, :nm1]] and compute V = V_basis @ V_M_desc
    var v_basis = ScratchBuf[DType.float64](n * n)
    for row in range(n):
        v_basis.ptr.unsafe_store(row * n, v1.ptr.unsafe_load(row * n + nm1))
        for col in range(nm1):
            v_basis.ptr.unsafe_store(
                row * n + 1 + col, v1.ptr.unsafe_load(row * n + col)
            )
    gemm_real[DType.float64](
        False,
        False,
        n,
        n,
        n,
        1.0,
        v_basis.ptr,
        n,
        v_m_desc.ptr,
        n,
        0.0,
        v_out,
        n,
    )

    _ = v_basis.count
    _ = u_m_desc.count
    _ = v_m_desc.count
    _ = u_m.count
    _ = s_asc.count
    _ = v_m.count
    _ = d_arr.count
    _ = z_arr.count
    _ = u1.count
    _ = s1.count
    _ = v1.count


# ---------------------------------------------------------------------------
# Stage 1: Blocked Householder Bidiagonalization (DGEBRD / ZGEBRD, NB = 32)
# ---------------------------------------------------------------------------


def _dgebrd(
    m: Int,
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    tau_q: Pointer[Float64, MutUntrackedOrigin],
    tau_p: Pointer[Float64, MutUntrackedOrigin],
):
    """Blocked real Householder bidiagonalization for ``m >= n`` (``Q_L^T A Q_R = B``).
    """
    if m <= 0 or n <= 0:
        return
    var v_buf = ScratchBuf[DType.float64](m * _BRD_NB)
    var y_buf = ScratchBuf[DType.float64](n * _BRD_NB)
    var x_buf = ScratchBuf[DType.float64](m * _BRD_NB)
    var u_buf = ScratchBuf[DType.float64](n * _BRD_NB)
    var tmp1 = ScratchBuf[DType.float64](_BRD_NB)
    var tmp2 = ScratchBuf[DType.float64](_BRD_NB)
    var col_buf = ScratchBuf[DType.float64](m)
    var row_buf = ScratchBuf[DType.float64](n)

    var k = 0
    while k < n:
        var m_rem = m - k
        var n_rem = n - k
        var ib = _BRD_NB if n_rem >= _BRD_NB else n_rem
        var v_mat = v_buf.ptr
        var y_mat = y_buf.ptr
        var x_mat = x_buf.ptr
        var u_mat = u_buf.ptr

        for i in range(ib):
            var gk = k + i
            # 1. Update column i of A[k+i:m, k+i]: a -= V[i:m_rem, :i] @ Y[i, :i]^T + X[i:m_rem, :i] @ U[i, :i]^T
            for r in range(i, m_rem):
                var val = a.unsafe_load((k + r) * n + gk)
                for t in range(i):
                    val -= v_mat.unsafe_load(r * ib + t) * y_mat.unsafe_load(
                        i * ib + t
                    ) + x_mat.unsafe_load(r * ib + t) * u_mat.unsafe_load(
                        i * ib + t
                    )
                a.unsafe_store((k + r) * n + gk, val)

            # 2. Generate left reflector v_i from A[k+i:m, k+i]
            var len_v = m_rem - i
            var alpha = a.unsafe_load(gk * n + gk)
            for r in range(1, len_v):
                col_buf.ptr.unsafe_store(
                    r - 1, a.unsafe_load((gk + r) * n + gk)
                )
            var lres = larfg_real[DType.float64](len_v, alpha, col_buf.ptr, 1)
            var beta_q = lres[0]
            var tq = lres[1]
            d.unsafe_store(gk, beta_q)
            tau_q.unsafe_store(gk, tq)
            a.unsafe_store(gk * n + gk, beta_q)
            for r in range(i):
                v_mat.unsafe_store(r * ib + i, 0.0)
            v_mat.unsafe_store(i * ib + i, 1.0)
            for r in range(1, len_v):
                var vr = col_buf.ptr.unsafe_load(r - 1)
                a.unsafe_store((gk + r) * n + gk, vr)
                v_mat.unsafe_store((i + r) * ib + i, vr)

            # 3. Compute y_i = tq * A_rem^T @ v_i for indices j in [i+1 .. n_rem-1]
            for j in range(i + 1):
                y_mat.unsafe_store(j * ib + i, 0.0)
            if i + 1 < n_rem:
                if tq == 0.0:
                    for j in range(i + 1, n_rem):
                        y_mat.unsafe_store(j * ib + i, 0.0)
                else:
                    # w[j] = sum_{r=i}^{m_rem-1} A[k+r, k+j] * v_i[r]
                    var ncols = n_rem - (i + 1)
                    for j in range(ncols):
                        row_buf.ptr.unsafe_store(j, 0.0)
                    for r in range(i, m_rem):
                        var vr = v_mat.unsafe_load(r * ib + i)
                        if vr != 0.0:
                            var arow = a.unsafe_offset((k + r) * n + gk + 1)
                            var vvr = SIMD[DType.float64, 4](vr)
                            var j = 0
                            while j + 4 <= ncols:
                                var acc = row_buf.ptr.unsafe_load[width=4](j)
                                var av = arow.unsafe_load[width=4](j)
                                row_buf.ptr.unsafe_store[width=4](
                                    j, vvr.fma(av, acc)
                                )
                                j += 4
                            while j < ncols:
                                row_buf.ptr.unsafe_store(
                                    j,
                                    row_buf.ptr.unsafe_load(j)
                                    + vr * arow.unsafe_load(j),
                                )
                                j += 1
                    # tmp1[t] = V[i:m_rem, t]^T v_i, tmp2[t] = X[i:m_rem, t]^T v_i
                    for t in range(i):
                        var s1: Float64 = 0.0
                        var s2: Float64 = 0.0
                        for r in range(i, m_rem):
                            var vr = v_mat.unsafe_load(r * ib + i)
                            s1 += v_mat.unsafe_load(r * ib + t) * vr
                            s2 += x_mat.unsafe_load(r * ib + t) * vr
                        tmp1.ptr.unsafe_store(t, s1)
                        tmp2.ptr.unsafe_store(t, s2)
                    for j in range(i + 1, n_rem):
                        var val = row_buf.ptr.unsafe_load(j - (i + 1))
                        for t in range(i):
                            val -= y_mat.unsafe_load(
                                j * ib + t
                            ) * tmp1.ptr.unsafe_load(t) + u_mat.unsafe_load(
                                j * ib + t
                            ) * tmp2.ptr.unsafe_load(
                                t
                            )
                        y_mat.unsafe_store(j * ib + i, tq * val)

            # 4. Update row i of A[k+i, k+i+1:n]
            for j in range(i + 1, n_rem):
                var val = a.unsafe_load(gk * n + k + j)
                for t in range(i + 1):
                    val -= v_mat.unsafe_load(i * ib + t) * y_mat.unsafe_load(
                        j * ib + t
                    )
                for t in range(i):
                    val -= x_mat.unsafe_load(i * ib + t) * u_mat.unsafe_load(
                        j * ib + t
                    )
                a.unsafe_store(gk * n + k + j, val)

            # 5. Generate right reflector u_i from A[k+i, k+i+1:n]
            for j in range(i + 1):
                u_mat.unsafe_store(j * ib + i, 0.0)
            for r in range(i + 1):
                x_mat.unsafe_store(r * ib + i, 0.0)
            if gk < n - 1:
                var len_u = n_rem - (i + 1)
                var alpha_r = a.unsafe_load(gk * n + gk + 1)
                for j in range(1, len_u):
                    row_buf.ptr.unsafe_store(
                        j - 1, a.unsafe_load(gk * n + gk + 1 + j)
                    )
                var rres = larfg_real[DType.float64](
                    len_u, alpha_r, row_buf.ptr, 1
                )
                var beta_p = rres[0]
                var tp = rres[1]
                e.unsafe_store(gk, beta_p)
                tau_p.unsafe_store(gk, tp)
                a.unsafe_store(gk * n + gk + 1, beta_p)
                u_mat.unsafe_store((i + 1) * ib + i, 1.0)
                for j in range(1, len_u):
                    var uj = row_buf.ptr.unsafe_load(j - 1)
                    a.unsafe_store(gk * n + gk + 1 + j, uj)
                    u_mat.unsafe_store((i + 1 + j) * ib + i, uj)

                # 6. Compute x_i = tp * A_after_Hi @ u_i for rows r in [i+1 .. m_rem-1]
                if tp == 0.0:
                    for r in range(i + 1, m_rem):
                        x_mat.unsafe_store(r * ib + i, 0.0)
                else:
                    # Copy u_i[i+1..n_rem-1] contiguously into row_buf
                    for j in range(len_u):
                        row_buf.ptr.unsafe_store(
                            j, u_mat.unsafe_load((i + 1 + j) * ib + i)
                        )
                    # tmp1[t] = Y[i+1:n_rem, t]^T u_i (t=0..i), tmp2[t] = U[i+1:n_rem, t]^T u_i (t=0..i-1)
                    for t in range(i + 1):
                        var s1: Float64 = 0.0
                        for j in range(len_u):
                            s1 += y_mat.unsafe_load(
                                (i + 1 + j) * ib + t
                            ) * row_buf.ptr.unsafe_load(j)
                        tmp1.ptr.unsafe_store(t, s1)
                    for t in range(i):
                        var s2: Float64 = 0.0
                        for j in range(len_u):
                            s2 += u_mat.unsafe_load(
                                (i + 1 + j) * ib + t
                            ) * row_buf.ptr.unsafe_load(j)
                        tmp2.ptr.unsafe_store(t, s2)
                    for r in range(i + 1, m_rem):
                        var arow = a.unsafe_offset((k + r) * n + gk + 1)
                        var acc = SIMD[DType.float64, 4](0.0)
                        var j = 0
                        while j + 4 <= len_u:
                            acc = arow.unsafe_load[width=4](j).fma(
                                row_buf.ptr.unsafe_load[width=4](j), acc
                            )
                            j += 4
                        var val = acc.reduce_add()
                        while j < len_u:
                            val += arow.unsafe_load(
                                j
                            ) * row_buf.ptr.unsafe_load(j)
                            j += 1
                        for t in range(i + 1):
                            val -= v_mat.unsafe_load(
                                r * ib + t
                            ) * tmp1.ptr.unsafe_load(t)
                        for t in range(i):
                            val -= x_mat.unsafe_load(
                                r * ib + t
                            ) * tmp2.ptr.unsafe_load(t)
                        x_mat.unsafe_store(r * ib + i, tp * val)
            else:
                for j in range(i + 1, n_rem):
                    u_mat.unsafe_store(j * ib + i, 0.0)
                for r in range(i + 1, m_rem):
                    x_mat.unsafe_store(r * ib + i, 0.0)

        # 7. Level-3 GEMM trailing update: A[k+ib:m, k+ib:n] -= V2 @ Y2^T + X2 @ U2^T
        var rem_m = m_rem - ib
        var rem_n = n_rem - ib
        if rem_m > 0 and rem_n > 0:
            var a22 = a.unsafe_offset((k + ib) * n + (k + ib))
            gemm_real[DType.float64](
                False,
                True,
                rem_m,
                rem_n,
                ib,
                -1.0,
                v_mat.unsafe_offset(ib * ib),
                ib,
                y_mat.unsafe_offset(ib * ib),
                ib,
                1.0,
                a22,
                n,
            )
            gemm_real[DType.float64](
                False,
                True,
                rem_m,
                rem_n,
                ib,
                -1.0,
                x_mat.unsafe_offset(ib * ib),
                ib,
                u_mat.unsafe_offset(ib * ib),
                ib,
                1.0,
                a22,
                n,
            )
        k += ib

    _ = v_buf.count
    _ = y_buf.count
    _ = x_buf.count
    _ = u_buf.count
    _ = tmp1.count
    _ = tmp2.count
    _ = col_buf.count
    _ = row_buf.count


def _zgebrd(
    m: Int,
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    d: Pointer[Float64, MutUntrackedOrigin],
    e: Pointer[Float64, MutUntrackedOrigin],
    tau_q: Pointer[Float64, MutUntrackedOrigin],
    tau_p: Pointer[Float64, MutUntrackedOrigin],
):
    """Blocked complex Householder bidiagonalization for ``m >= n`` (``Q_L^H A Q_R = B``).
    """
    if m <= 0 or n <= 0:
        return
    var v_buf = ScratchBuf[DType.float64](2 * m * _BRD_NB)
    var y_buf = ScratchBuf[DType.float64](2 * n * _BRD_NB)
    var x_buf = ScratchBuf[DType.float64](2 * m * _BRD_NB)
    var u_buf = ScratchBuf[DType.float64](2 * n * _BRD_NB)
    var tmp1 = ScratchBuf[DType.float64](2 * _BRD_NB)
    var tmp2 = ScratchBuf[DType.float64](2 * _BRD_NB)
    var col_buf = ScratchBuf[DType.float64](2 * m)
    var row_buf = ScratchBuf[DType.float64](2 * n)

    var k = 0
    while k < n:
        var m_rem = m - k
        var n_rem = n - k
        var ib = _BRD_NB if n_rem >= _BRD_NB else n_rem
        var v_mat = v_buf.ptr
        var y_mat = y_buf.ptr
        var x_mat = x_buf.ptr
        var u_mat = u_buf.ptr

        for i in range(ib):
            var gk = k + i
            # 1. Update column i of A: a -= V[r, :i] * conj(Y[i, :i]) + X[r, :i] * conj(U[i, :i])
            for r in range(i, m_rem):
                var aidx = 2 * ((k + r) * n + gk)
                var ar = a.unsafe_load(aidx)
                var ai = a.unsafe_load(aidx + 1)
                for t in range(i):
                    var vr = v_mat.unsafe_load(2 * (r * ib + t))
                    var vi = v_mat.unsafe_load(2 * (r * ib + t) + 1)
                    var yr = y_mat.unsafe_load(2 * (i * ib + t))
                    var yi = -y_mat.unsafe_load(2 * (i * ib + t) + 1)
                    ar -= vr * yr - vi * yi
                    ai -= vr * yi + vi * yr
                    var xr = x_mat.unsafe_load(2 * (r * ib + t))
                    var xi = x_mat.unsafe_load(2 * (r * ib + t) + 1)
                    var ur = u_mat.unsafe_load(2 * (i * ib + t))
                    var ui = -u_mat.unsafe_load(2 * (i * ib + t) + 1)
                    ar -= xr * ur - xi * ui
                    ai -= xr * ui + xi * ur
                a.unsafe_store(aidx, ar)
                a.unsafe_store(aidx + 1, ai)

            # 2. Generate left reflector v_i from A[k+i:m, k+i]
            var len_v = m_rem - i
            var a0_idx = 2 * (gk * n + gk)
            var al_re = a.unsafe_load(a0_idx)
            var al_im = a.unsafe_load(a0_idx + 1)
            for r in range(1, len_v):
                var idx = 2 * ((gk + r) * n + gk)
                col_buf.ptr.unsafe_store(2 * (r - 1), a.unsafe_load(idx))
                col_buf.ptr.unsafe_store(
                    2 * (r - 1) + 1, a.unsafe_load(idx + 1)
                )
            var lres = larfg_complex[DType.float64](
                len_v, al_re, al_im, col_buf.ptr, 1
            )
            var beta_q = lres[0]
            var tq_r = lres[1]
            var tq_i = lres[2]
            d.unsafe_store(gk, beta_q)
            tau_q.unsafe_store(2 * gk, tq_r)
            tau_q.unsafe_store(2 * gk + 1, tq_i)
            a.unsafe_store(a0_idx, beta_q)
            a.unsafe_store(a0_idx + 1, 0.0)
            for r in range(i):
                v_mat.unsafe_store(2 * (r * ib + i), 0.0)
                v_mat.unsafe_store(2 * (r * ib + i) + 1, 0.0)
            v_mat.unsafe_store(2 * (i * ib + i), 1.0)
            v_mat.unsafe_store(2 * (i * ib + i) + 1, 0.0)
            for r in range(1, len_v):
                var vr = col_buf.ptr.unsafe_load(2 * (r - 1))
                var vi = col_buf.ptr.unsafe_load(2 * (r - 1) + 1)
                var idx = 2 * ((gk + r) * n + gk)
                a.unsafe_store(idx, vr)
                a.unsafe_store(idx + 1, vi)
                v_mat.unsafe_store(2 * ((i + r) * ib + i), vr)
                v_mat.unsafe_store(2 * ((i + r) * ib + i) + 1, vi)

            # 3. Compute y_i = tau_q * A_rem^H @ v_i for j in [i+1 .. n_rem-1]
            for j in range(i + 1):
                y_mat.unsafe_store(2 * (j * ib + i), 0.0)
                y_mat.unsafe_store(2 * (j * ib + i) + 1, 0.0)
            if i + 1 < n_rem:
                if tq_r == 0.0 and tq_i == 0.0:
                    for j in range(i + 1, n_rem):
                        y_mat.unsafe_store(2 * (j * ib + i), 0.0)
                        y_mat.unsafe_store(2 * (j * ib + i) + 1, 0.0)
                else:
                    var ncols = n_rem - (i + 1)
                    for j in range(2 * ncols):
                        row_buf.ptr.unsafe_store(j, 0.0)
                    # w[j] = sum_{r=i}^{m_rem-1} conj(A[k+r, k+j]) * v_i[r]
                    for r in range(i, m_rem):
                        var vr = v_mat.unsafe_load(2 * (r * ib + i))
                        var vi = v_mat.unsafe_load(2 * (r * ib + i) + 1)
                        if vr != 0.0 or vi != 0.0:
                            var arow = a.unsafe_offset(
                                2 * ((k + r) * n + gk + 1)
                            )
                            for j in range(ncols):
                                var ar = arow.unsafe_load(2 * j)
                                var ai = arow.unsafe_load(2 * j + 1)
                                # conj(a) * v = (ar - i*ai)*(vr + i*vi)
                                var pr = ar * vr + ai * vi
                                var pi = ar * vi - ai * vr
                                row_buf.ptr.unsafe_store(
                                    2 * j, row_buf.ptr.unsafe_load(2 * j) + pr
                                )
                                row_buf.ptr.unsafe_store(
                                    2 * j + 1,
                                    row_buf.ptr.unsafe_load(2 * j + 1) + pi,
                                )
                    # tmp1[t] = V[:, t]^H v_i, tmp2[t] = X[:, t]^H v_i
                    for t in range(i):
                        var s1r: Float64 = 0.0
                        var s1i: Float64 = 0.0
                        var s2r: Float64 = 0.0
                        var s2i: Float64 = 0.0
                        for r in range(i, m_rem):
                            var vr = v_mat.unsafe_load(2 * (r * ib + i))
                            var vi = v_mat.unsafe_load(2 * (r * ib + i) + 1)
                            var vtr = v_mat.unsafe_load(2 * (r * ib + t))
                            var vti = v_mat.unsafe_load(2 * (r * ib + t) + 1)
                            s1r += vtr * vr + vti * vi
                            s1i += vtr * vi - vti * vr
                            var xtr = x_mat.unsafe_load(2 * (r * ib + t))
                            var xti = x_mat.unsafe_load(2 * (r * ib + t) + 1)
                            s2r += xtr * vr + xti * vi
                            s2i += xtr * vi - xti * vr
                        tmp1.ptr.unsafe_store(2 * t, s1r)
                        tmp1.ptr.unsafe_store(2 * t + 1, s1i)
                        tmp2.ptr.unsafe_store(2 * t, s2r)
                        tmp2.ptr.unsafe_store(2 * t + 1, s2i)
                    for j in range(i + 1, n_rem):
                        var wr = row_buf.ptr.unsafe_load(2 * (j - (i + 1)))
                        var wi = row_buf.ptr.unsafe_load(2 * (j - (i + 1)) + 1)
                        for t in range(i):
                            var yr = y_mat.unsafe_load(2 * (j * ib + t))
                            var yi = y_mat.unsafe_load(2 * (j * ib + t) + 1)
                            var t1r = tmp1.ptr.unsafe_load(2 * t)
                            var t1i = tmp1.ptr.unsafe_load(2 * t + 1)
                            wr -= yr * t1r - yi * t1i
                            wi -= yr * t1i + yi * t1r
                            var ur = u_mat.unsafe_load(2 * (j * ib + t))
                            var ui = u_mat.unsafe_load(2 * (j * ib + t) + 1)
                            var t2r = tmp2.ptr.unsafe_load(2 * t)
                            var t2i = tmp2.ptr.unsafe_load(2 * t + 1)
                            wr -= ur * t2r - ui * t2i
                            wi -= ur * t2i + ui * t2r
                        y_mat.unsafe_store(
                            2 * (j * ib + i), tq_r * wr - tq_i * wi
                        )
                        y_mat.unsafe_store(
                            2 * (j * ib + i) + 1, tq_r * wi + tq_i * wr
                        )

            # 4. Update row i of A[k+i, k+i+1:n]
            for j in range(i + 1, n_rem):
                var aidx = 2 * (gk * n + k + j)
                var ar = a.unsafe_load(aidx)
                var ai = a.unsafe_load(aidx + 1)
                for t in range(i + 1):
                    var vr = v_mat.unsafe_load(2 * (i * ib + t))
                    var vi = v_mat.unsafe_load(2 * (i * ib + t) + 1)
                    var yr = y_mat.unsafe_load(2 * (j * ib + t))
                    var yi = -y_mat.unsafe_load(2 * (j * ib + t) + 1)
                    ar -= vr * yr - vi * yi
                    ai -= vr * yi + vi * yr
                for t in range(i):
                    var xr = x_mat.unsafe_load(2 * (i * ib + t))
                    var xi = x_mat.unsafe_load(2 * (i * ib + t) + 1)
                    var ur = u_mat.unsafe_load(2 * (j * ib + t))
                    var ui = -u_mat.unsafe_load(2 * (j * ib + t) + 1)
                    ar -= xr * ur - xi * ui
                    ai -= xr * ui + xi * ur
                a.unsafe_store(aidx, ar)
                a.unsafe_store(aidx + 1, ai)

            # 5. Generate right reflector u_i from conj(A[k+i, k+i+1:n])
            for j in range(i + 1):
                u_mat.unsafe_store(2 * (j * ib + i), 0.0)
                u_mat.unsafe_store(2 * (j * ib + i) + 1, 0.0)
            for r in range(i + 1):
                x_mat.unsafe_store(2 * (r * ib + i), 0.0)
                x_mat.unsafe_store(2 * (r * ib + i) + 1, 0.0)
            if gk < n - 1:
                var len_u = n_rem - (i + 1)
                var r0_idx = 2 * (gk * n + gk + 1)
                var r_re = a.unsafe_load(r0_idx)
                var r_im = -a.unsafe_load(r0_idx + 1)  # conjugated!
                for j in range(1, len_u):
                    var idx = 2 * (gk * n + gk + 1 + j)
                    row_buf.ptr.unsafe_store(2 * (j - 1), a.unsafe_load(idx))
                    row_buf.ptr.unsafe_store(
                        2 * (j - 1) + 1, -a.unsafe_load(idx + 1)
                    )
                var rres = larfg_complex[DType.float64](
                    len_u, r_re, r_im, row_buf.ptr, 1
                )
                var beta_p = rres[0]
                var tp_r = rres[1]
                var tp_i = rres[2]
                e.unsafe_store(gk, beta_p)
                tau_p.unsafe_store(2 * gk, tp_r)
                tau_p.unsafe_store(2 * gk + 1, tp_i)
                a.unsafe_store(r0_idx, beta_p)
                a.unsafe_store(r0_idx + 1, 0.0)
                u_mat.unsafe_store(2 * ((i + 1) * ib + i), 1.0)
                u_mat.unsafe_store(2 * ((i + 1) * ib + i) + 1, 0.0)
                for j in range(1, len_u):
                    var ur = row_buf.ptr.unsafe_load(2 * (j - 1))
                    var ui = row_buf.ptr.unsafe_load(2 * (j - 1) + 1)
                    var idx = 2 * (gk * n + gk + 1 + j)
                    a.unsafe_store(idx, ur)
                    a.unsafe_store(idx + 1, ui)
                    u_mat.unsafe_store(2 * ((i + 1 + j) * ib + i), ur)
                    u_mat.unsafe_store(2 * ((i + 1 + j) * ib + i) + 1, ui)

                # 6. Compute x_i = tau_p * A_after_Hi @ u_i for rows r in [i+1 .. m_rem-1]
                if tp_r == 0.0 and tp_i == 0.0:
                    for r in range(i + 1, m_rem):
                        x_mat.unsafe_store(2 * (r * ib + i), 0.0)
                        x_mat.unsafe_store(2 * (r * ib + i) + 1, 0.0)
                else:
                    for j in range(len_u):
                        row_buf.ptr.unsafe_store(
                            2 * j, u_mat.unsafe_load(2 * ((i + 1 + j) * ib + i))
                        )
                        row_buf.ptr.unsafe_store(
                            2 * j + 1,
                            u_mat.unsafe_load(2 * ((i + 1 + j) * ib + i) + 1),
                        )
                    # tmp1[t] = Y[:, t]^H u_i (t=0..i), tmp2[t] = U[:, t]^H u_i (t=0..i-1)
                    for t in range(i + 1):
                        var s1r: Float64 = 0.0
                        var s1i: Float64 = 0.0
                        for j in range(len_u):
                            var ur = row_buf.ptr.unsafe_load(2 * j)
                            var ui = row_buf.ptr.unsafe_load(2 * j + 1)
                            var yr = y_mat.unsafe_load(
                                2 * ((i + 1 + j) * ib + t)
                            )
                            var yi = y_mat.unsafe_load(
                                2 * ((i + 1 + j) * ib + t) + 1
                            )
                            s1r += yr * ur + yi * ui
                            s1i += yr * ui - yi * ur
                        tmp1.ptr.unsafe_store(2 * t, s1r)
                        tmp1.ptr.unsafe_store(2 * t + 1, s1i)
                    for t in range(i):
                        var s2r: Float64 = 0.0
                        var s2i: Float64 = 0.0
                        for j in range(len_u):
                            var ur = row_buf.ptr.unsafe_load(2 * j)
                            var ui = row_buf.ptr.unsafe_load(2 * j + 1)
                            var utr = u_mat.unsafe_load(
                                2 * ((i + 1 + j) * ib + t)
                            )
                            var uti = u_mat.unsafe_load(
                                2 * ((i + 1 + j) * ib + t) + 1
                            )
                            s2r += utr * ur + uti * ui
                            s2i += utr * ui - uti * ur
                        tmp2.ptr.unsafe_store(2 * t, s2r)
                        tmp2.ptr.unsafe_store(2 * t + 1, s2i)
                    for r in range(i + 1, m_rem):
                        var arow = a.unsafe_offset(2 * ((k + r) * n + gk + 1))
                        var vr_sum: Float64 = 0.0
                        var vi_sum: Float64 = 0.0
                        for j in range(len_u):
                            var ar = arow.unsafe_load(2 * j)
                            var ai = arow.unsafe_load(2 * j + 1)
                            var ur = row_buf.ptr.unsafe_load(2 * j)
                            var ui = row_buf.ptr.unsafe_load(2 * j + 1)
                            vr_sum += ar * ur - ai * ui
                            vi_sum += ar * ui + ai * ur
                        for t in range(i + 1):
                            var vr = v_mat.unsafe_load(2 * (r * ib + t))
                            var vi = v_mat.unsafe_load(2 * (r * ib + t) + 1)
                            var t1r = tmp1.ptr.unsafe_load(2 * t)
                            var t1i = tmp1.ptr.unsafe_load(2 * t + 1)
                            vr_sum -= vr * t1r - vi * t1i
                            vi_sum -= vr * t1i + vi * t1r
                        for t in range(i):
                            var xr = x_mat.unsafe_load(2 * (r * ib + t))
                            var xi = x_mat.unsafe_load(2 * (r * ib + t) + 1)
                            var t2r = tmp2.ptr.unsafe_load(2 * t)
                            var t2i = tmp2.ptr.unsafe_load(2 * t + 1)
                            vr_sum -= xr * t2r - xi * t2i
                            vi_sum -= xr * t2i + xi * t2r
                        x_mat.unsafe_store(
                            2 * (r * ib + i), tp_r * vr_sum - tp_i * vi_sum
                        )
                        x_mat.unsafe_store(
                            2 * (r * ib + i) + 1, tp_r * vi_sum + tp_i * vr_sum
                        )
            else:
                for j in range(i + 1, n_rem):
                    u_mat.unsafe_store(2 * (j * ib + i), 0.0)
                    u_mat.unsafe_store(2 * (j * ib + i) + 1, 0.0)
                for r in range(i + 1, m_rem):
                    x_mat.unsafe_store(2 * (r * ib + i), 0.0)
                    x_mat.unsafe_store(2 * (r * ib + i) + 1, 0.0)

        # 7. Level-3 GEMM trailing update: A22 -= V2 @ Y2^H + X2 @ U2^H
        var rem_m = m_rem - ib
        var rem_n = n_rem - ib
        if rem_m > 0 and rem_n > 0:
            var a22 = a.unsafe_offset(2 * ((k + ib) * n + (k + ib)))
            gemm_complex[DType.float64](
                OP_N,
                OP_H,
                rem_m,
                rem_n,
                ib,
                -1.0,
                0.0,
                v_mat.unsafe_offset(2 * ib * ib),
                ib,
                y_mat.unsafe_offset(2 * ib * ib),
                ib,
                1.0,
                0.0,
                a22,
                n,
            )
            gemm_complex[DType.float64](
                OP_N,
                OP_H,
                rem_m,
                rem_n,
                ib,
                -1.0,
                0.0,
                x_mat.unsafe_offset(2 * ib * ib),
                ib,
                u_mat.unsafe_offset(2 * ib * ib),
                ib,
                1.0,
                0.0,
                a22,
                n,
            )
        k += ib

    _ = v_buf.count
    _ = y_buf.count
    _ = x_buf.count
    _ = u_buf.count
    _ = tmp1.count
    _ = tmp2.count
    _ = col_buf.count
    _ = row_buf.count


# ---------------------------------------------------------------------------
# Stage 3: Single-matrix real & complex SVD drivers (tall + Chan R-SVD + wide)
# ---------------------------------------------------------------------------


def _svd_tall_real(
    m: Int,
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    compute_uv: Bool,
    full_matrices: Bool,
    u_out: Pointer[Float64, MutUntrackedOrigin],
    s_out: Pointer[Float64, MutUntrackedOrigin],
    vh_out: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Compute real SVD for ``m >= n > 0`` (modifies ``a`` in place)."""
    # Chan's R-SVD optimization when M >= 1.6 * N (strictly tall)
    if m > n and 5 * m >= 8 * n and n > 0:
        var tau_qr = ScratchBuf[DType.float64](n)
        geqrf_real[DType.float64](m, n, a, n, tau_qr.ptr)
        var r_mat = ScratchBuf[DType.float64](n * n, zero=True)
        for i in range(n):
            for j in range(i, n):
                r_mat.ptr.unsafe_store(i * n + j, a.unsafe_load(i * n + j))
        if not compute_uv:
            _svd_tall_real(n, n, r_mat.ptr, False, False, u_out, s_out, vh_out)
        else:
            var ur = ScratchBuf[DType.float64](n * n)
            _svd_tall_real(n, n, r_mat.ptr, True, True, ur.ptr, s_out, vh_out)
            var mu = m if full_matrices else n
            for i in range(m * mu):
                u_out.unsafe_store(i, 0.0)
            for i in range(n):
                for j in range(n):
                    u_out.unsafe_store(
                        i * mu + j, ur.ptr.unsafe_load(i * n + j)
                    )
            if full_matrices:
                for i in range(n, m):
                    u_out.unsafe_store(i * mu + i, 1.0)
            ormqr_left_real[DType.float64](
                False, m, mu, n, a, n, tau_qr.ptr, u_out, mu
            )
            _ = ur.count
        _ = r_mat.count
        _ = tau_qr.count
        return

    var d = ScratchBuf[DType.float64](n)
    var e = ScratchBuf[DType.float64](n, zero=True)
    var tau_q = ScratchBuf[DType.float64](n)
    var tau_p = ScratchBuf[DType.float64](n)
    _dgebrd(m, n, a, d.ptr, e.ptr, tau_q.ptr, tau_p.ptr)

    if not compute_uv:
        var dummy = ScratchBuf[DType.float64](1)
        _dbdsqr(n, d.ptr, e.ptr, False, dummy.ptr, dummy.ptr, True)
        for i in range(n):
            s_out.unsafe_store(i, d.ptr.unsafe_load(i))
        _ = dummy.count
    else:
        var ub = ScratchBuf[DType.float64](n * n)
        var vb = ScratchBuf[DType.float64](n * n)
        _bdsdc_square(n, d.ptr, e.ptr, ub.ptr, s_out, vb.ptr)

        # Back-transform U = Q_L @ [U_B, 0; 0, I]
        var mu = m if full_matrices else n
        for idx in range(m * mu):
            u_out.unsafe_store(idx, 0.0)
        for i in range(n):
            for j in range(n):
                u_out.unsafe_store(i * mu + j, ub.ptr.unsafe_load(i * n + j))
        if full_matrices:
            for i in range(n, m):
                u_out.unsafe_store(i * mu + i, 1.0)
        ormqr_left_real[DType.float64](
            False, m, mu, n, a, n, tau_q.ptr, u_out, mu
        )

        # Back-transform V = Q_R @ V_B (Q_R acts on rows 1..n-1 with n-1 reflectors)
        if n > 1:
            var nm1 = n - 1
            var ur_mat = ScratchBuf[DType.float64](nm1 * nm1, zero=True)
            for col in range(nm1):
                for row in range(col + 1, nm1):
                    # Right reflector col is stored in row col of A at cols col+2..n-1
                    ur_mat.ptr.unsafe_store(
                        row * nm1 + col, a.unsafe_load(col * n + row + 1)
                    )
            ormqr_left_real[DType.float64](
                False,
                nm1,
                n,
                nm1,
                ur_mat.ptr,
                nm1,
                tau_p.ptr,
                vb.ptr.unsafe_offset(n),
                n,
            )
            _ = ur_mat.count
        # Vh = V^T
        for i in range(n):
            for j in range(n):
                vh_out.unsafe_store(i * n + j, vb.ptr.unsafe_load(j * n + i))
        _ = ub.count
        _ = vb.count

    _ = d.count
    _ = e.count
    _ = tau_q.count
    _ = tau_p.count


def _svd_tall_complex(
    m: Int,
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    compute_uv: Bool,
    full_matrices: Bool,
    u_out: Pointer[Float64, MutUntrackedOrigin],
    s_out: Pointer[Float64, MutUntrackedOrigin],
    vh_out: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Compute complex SVD for ``m >= n > 0`` (modifies ``a`` in place)."""
    # Chan's R-SVD optimization when M >= 1.6 * N (strictly tall)
    if m > n and 5 * m >= 8 * n and n > 0:
        var tau_qr = ScratchBuf[DType.float64](2 * n)
        geqrf_complex[DType.float64](m, n, a, n, tau_qr.ptr)
        var r_mat = ScratchBuf[DType.float64](2 * n * n, zero=True)
        for i in range(n):
            for j in range(i, n):
                var idx = 2 * (i * n + j)
                r_mat.ptr.unsafe_store(idx, a.unsafe_load(idx))
                r_mat.ptr.unsafe_store(idx + 1, a.unsafe_load(idx + 1))
        if not compute_uv:
            _svd_tall_complex(
                n, n, r_mat.ptr, False, False, u_out, s_out, vh_out
            )
        else:
            var ur = ScratchBuf[DType.float64](2 * n * n)
            _svd_tall_complex(
                n, n, r_mat.ptr, True, True, ur.ptr, s_out, vh_out
            )
            var mu = m if full_matrices else n
            for idx in range(2 * m * mu):
                u_out.unsafe_store(idx, 0.0)
            for i in range(n):
                for j in range(n):
                    var s_idx = 2 * (i * n + j)
                    var d_idx = 2 * (i * mu + j)
                    u_out.unsafe_store(d_idx, ur.ptr.unsafe_load(s_idx))
                    u_out.unsafe_store(d_idx + 1, ur.ptr.unsafe_load(s_idx + 1))
            if full_matrices:
                for i in range(n, m):
                    u_out.unsafe_store(2 * (i * mu + i), 1.0)
            unmqr_left_complex[DType.float64](
                False, m, mu, n, a, n, tau_qr.ptr, u_out, mu
            )
            _ = ur.count
        _ = r_mat.count
        _ = tau_qr.count
        return

    var d = ScratchBuf[DType.float64](n)
    var e = ScratchBuf[DType.float64](n, zero=True)
    var tau_q = ScratchBuf[DType.float64](2 * n)
    var tau_p = ScratchBuf[DType.float64](2 * n)
    _zgebrd(m, n, a, d.ptr, e.ptr, tau_q.ptr, tau_p.ptr)

    if not compute_uv:
        var dummy = ScratchBuf[DType.float64](1)
        _dbdsqr(n, d.ptr, e.ptr, False, dummy.ptr, dummy.ptr, True)
        for i in range(n):
            s_out.unsafe_store(i, d.ptr.unsafe_load(i))
        _ = dummy.count
    else:
        var ub = ScratchBuf[DType.float64](n * n)
        var vb = ScratchBuf[DType.float64](n * n)
        _bdsdc_square(n, d.ptr, e.ptr, ub.ptr, s_out, vb.ptr)

        # Back-transform U = Q_L @ [U_B, 0; 0, I]
        var mu = m if full_matrices else n
        for idx in range(2 * m * mu):
            u_out.unsafe_store(idx, 0.0)
        for i in range(n):
            for j in range(n):
                u_out.unsafe_store(
                    2 * (i * mu + j), ub.ptr.unsafe_load(i * n + j)
                )
        if full_matrices:
            for i in range(n, m):
                u_out.unsafe_store(2 * (i * mu + i), 1.0)
        unmqr_left_complex[DType.float64](
            False, m, mu, n, a, n, tau_q.ptr, u_out, mu
        )

        # Back-transform V = Q_R @ V_B (complex)
        var vc = ScratchBuf[DType.float64](2 * n * n, zero=True)
        for i in range(n):
            for j in range(n):
                vc.ptr.unsafe_store(
                    2 * (i * n + j), vb.ptr.unsafe_load(i * n + j)
                )
        if n > 1:
            var nm1 = n - 1
            var ur_mat = ScratchBuf[DType.float64](2 * nm1 * nm1, zero=True)
            for col in range(nm1):
                for row in range(col + 1, nm1):
                    var s_idx = 2 * (col * n + row + 1)
                    var d_idx = 2 * (row * nm1 + col)
                    ur_mat.ptr.unsafe_store(d_idx, a.unsafe_load(s_idx))
                    ur_mat.ptr.unsafe_store(d_idx + 1, a.unsafe_load(s_idx + 1))
            unmqr_left_complex[DType.float64](
                False,
                nm1,
                n,
                nm1,
                ur_mat.ptr,
                nm1,
                tau_p.ptr,
                vc.ptr.unsafe_offset(2 * n),
                n,
            )
            _ = ur_mat.count
        # Vh = V^H (conjugate transpose!)
        for i in range(n):
            for j in range(n):
                var s_idx = 2 * (j * n + i)
                var d_idx = 2 * (i * n + j)
                vh_out.unsafe_store(d_idx, vc.ptr.unsafe_load(s_idx))
                vh_out.unsafe_store(d_idx + 1, -vc.ptr.unsafe_load(s_idx + 1))
        _ = vc.count
        _ = ub.count
        _ = vb.count

    _ = d.count
    _ = e.count
    _ = tau_q.count
    _ = tau_p.count


def _svd_single_real(
    m: Int,
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    compute_uv: Bool,
    full_matrices: Bool,
    u_out: Pointer[Float64, MutUntrackedOrigin],
    s_out: Pointer[Float64, MutUntrackedOrigin],
    vh_out: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Compute real SVD for arbitrary ``m x n`` (``m, n > 0``)."""
    if m >= n:
        _svd_tall_real(m, n, a, compute_uv, full_matrices, u_out, s_out, vh_out)
        return
    # Wide matrix m < n: compute SVD of A^T (n x m), then swap U <-> V
    var at = ScratchBuf[DType.float64](n * m)
    for i in range(m):
        for j in range(n):
            at.ptr.unsafe_store(j * m + i, a.unsafe_load(i * n + j))
    if not compute_uv:
        _svd_tall_real(n, m, at.ptr, False, False, u_out, s_out, vh_out)
    else:
        var nc = n if full_matrices else m
        var ut_wide = ScratchBuf[DType.float64](n * nc)
        var vht_wide = ScratchBuf[DType.float64](m * m)
        _svd_tall_real(
            n, m, at.ptr, True, full_matrices, ut_wide.ptr, s_out, vht_wide.ptr
        )
        # U_orig (m x m) = Vht_wide^T
        for i in range(m):
            for j in range(m):
                u_out.unsafe_store(
                    i * m + j, vht_wide.ptr.unsafe_load(j * m + i)
                )
        # Vh_orig (nc x n) = Ut_wide^T
        for i in range(nc):
            for j in range(n):
                vh_out.unsafe_store(
                    i * n + j, ut_wide.ptr.unsafe_load(j * nc + i)
                )
        _ = ut_wide.count
        _ = vht_wide.count
    _ = at.count


def _svd_single_complex(
    m: Int,
    n: Int,
    a: Pointer[Float64, MutUntrackedOrigin],
    compute_uv: Bool,
    full_matrices: Bool,
    u_out: Pointer[Float64, MutUntrackedOrigin],
    s_out: Pointer[Float64, MutUntrackedOrigin],
    vh_out: Pointer[Float64, MutUntrackedOrigin],
) raises:
    """Compute complex SVD for arbitrary ``m x n`` (``m, n > 0``)."""
    if m >= n:
        _svd_tall_complex(
            m, n, a, compute_uv, full_matrices, u_out, s_out, vh_out
        )
        return
    # Wide matrix m < n: compute SVD of A^H (n x m): A^H = U_t S Vh_t
    # => A = Vh_t^H S U_t^H, so U_orig = Vh_t^H, Vh_orig = U_t^H!
    var ah = ScratchBuf[DType.float64](2 * n * m)
    for i in range(m):
        for j in range(n):
            var s_idx = 2 * (i * n + j)
            var d_idx = 2 * (j * m + i)
            ah.ptr.unsafe_store(d_idx, a.unsafe_load(s_idx))
            ah.ptr.unsafe_store(d_idx + 1, -a.unsafe_load(s_idx + 1))
    if not compute_uv:
        _svd_tall_complex(n, m, ah.ptr, False, False, u_out, s_out, vh_out)
    else:
        var nc = n if full_matrices else m
        var ut_wide = ScratchBuf[DType.float64](2 * n * nc)
        var vht_wide = ScratchBuf[DType.float64](2 * m * m)
        _svd_tall_complex(
            n, m, ah.ptr, True, full_matrices, ut_wide.ptr, s_out, vht_wide.ptr
        )
        # U_orig (m x m) = Vh_t^H
        for i in range(m):
            for j in range(m):
                var s_idx = 2 * (j * m + i)
                var d_idx = 2 * (i * m + j)
                u_out.unsafe_store(d_idx, vht_wide.ptr.unsafe_load(s_idx))
                u_out.unsafe_store(
                    d_idx + 1, -vht_wide.ptr.unsafe_load(s_idx + 1)
                )
        # Vh_orig (nc x n) = U_t^H
        for i in range(nc):
            for j in range(n):
                var s_idx = 2 * (j * nc + i)
                var d_idx = 2 * (i * n + j)
                vh_out.unsafe_store(d_idx, ut_wide.ptr.unsafe_load(s_idx))
                vh_out.unsafe_store(
                    d_idx + 1, -ut_wide.ptr.unsafe_load(s_idx + 1)
                )
        _ = ut_wide.count
        _ = vht_wide.count
    _ = ah.count


# ---------------------------------------------------------------------------
# Public API: svd, svdvals, and internal _cond_svdvals
# ---------------------------------------------------------------------------


def _fill_batched_identity(mut dst: NDArray, batch_count: Int, dim: Int):
    """Fill C-contiguous ``(..., dim, dim)`` array with identity matrices."""
    var code = dst.dtype().code
    var ptr = dst.data_ptr().unsafe_offset(dst.offset())
    if code == DTypeCode.FLOAT64:
        var p = ptr.unsafe_bitcast[Float64]()
        for b in range(batch_count):
            var base = b * dim * dim
            for i in range(dim * dim):
                p.unsafe_store(base + i, 0.0)
            for i in range(dim):
                p.unsafe_store(base + i * dim + i, 1.0)
    elif code == DTypeCode.FLOAT32:
        var p = ptr.unsafe_bitcast[Float32]()
        for b in range(batch_count):
            var base = b * dim * dim
            for i in range(dim * dim):
                p.unsafe_store(base + i, Float32(0.0))
            for i in range(dim):
                p.unsafe_store(base + i * dim + i, Float32(1.0))
    elif code == DTypeCode.COMPLEX128:
        var p = ptr.unsafe_bitcast[Float64]()
        for b in range(batch_count):
            var base = 2 * b * dim * dim
            for i in range(2 * dim * dim):
                p.unsafe_store(base + i, 0.0)
            for i in range(dim):
                p.unsafe_store(base + 2 * (i * dim + i), 1.0)
    else:
        var p = ptr.unsafe_bitcast[Float32]()
        for b in range(batch_count):
            var base = 2 * b * dim * dim
            for i in range(2 * dim * dim):
                p.unsafe_store(base + i, Float32(0.0))
            for i in range(dim):
                p.unsafe_store(base + 2 * (i * dim + i), Float32(1.0))
    _ = dst.size()


def _svd_hermitian_full(a: NDArray) raises -> SVDResult:
    """Fast path for ``svd(a, hermitian=True)`` delegating to ``eigh``."""
    assert_stacked_square(a)
    var res_code = common_type_1(a)
    var real_code = real_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var batch_count = shape_size(batch)
    var u_shape = batch.copy()
    u_shape.append(m)
    u_shape.append(m)
    var s_shape = batch.copy()
    s_shape.append(m)

    if batch_count == 0 or m == 0:
        return SVDResult(
            empty_result(u_shape, res_code),
            empty_result(s_shape, real_code),
            empty_result(u_shape, res_code),
        )
    if not array_all_finite(a):
        raise_svd_nonconvergence()

    var er = eigh(a, UPLO="L")
    var w_f64 = cast_work(er.eigenvalues, DTypeCode.FLOAT64)
    var v_work = cast_work(
        er.eigenvectors,
        DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64,
    )
    var u_work = empty_result(
        u_shape, DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
    )
    var s_work = empty_result(s_shape, DTypeCode.FLOAT64)
    var vh_work = empty_result(
        u_shape, DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
    )

    var w_ptr = (
        w_f64.data_ptr().unsafe_offset(w_f64.offset()).unsafe_bitcast[Float64]()
    )
    var s_ptr = (
        s_work.data_ptr()
        .unsafe_offset(s_work.offset())
        .unsafe_bitcast[Float64]()
    )
    var abs_w = ScratchBuf[DType.float64](m)
    var perm = IntScratch(m)

    if not is_cplx:
        var vp = (
            v_work.data_ptr()
            .unsafe_offset(v_work.offset())
            .unsafe_bitcast[Float64]()
        )
        var up = (
            u_work.data_ptr()
            .unsafe_offset(u_work.offset())
            .unsafe_bitcast[Float64]()
        )
        var vhp = (
            vh_work.data_ptr()
            .unsafe_offset(vh_work.offset())
            .unsafe_bitcast[Float64]()
        )
        for cell in range(batch_count):
            var wbase = cell * m
            var mbase = cell * m * m
            for i in range(m):
                abs_w.ptr.unsafe_store(i, abs(w_ptr.unsafe_load(wbase + i)))
                perm.ptr.unsafe_store(i, i)
            sort_desc_with_perm(abs_w.ptr, perm.ptr, m)
            for j in range(m):
                var src = perm.ptr.unsafe_load(j)
                var wval = w_ptr.unsafe_load(wbase + src)
                var sgn = libm_copysign(1.0, wval)
                s_ptr.unsafe_store(wbase + j, abs_w.ptr.unsafe_load(j))
                for i in range(m):
                    var uij = vp.unsafe_load(mbase + i * m + src)
                    up.unsafe_store(mbase + i * m + j, uij)
                    # Vh[j, i] = conj(uij * sgn)
                    vhp.unsafe_store(mbase + j * m + i, uij * sgn)
    else:
        var vp = (
            v_work.data_ptr()
            .unsafe_offset(v_work.offset())
            .unsafe_bitcast[Float64]()
        )
        var up = (
            u_work.data_ptr()
            .unsafe_offset(u_work.offset())
            .unsafe_bitcast[Float64]()
        )
        var vhp = (
            vh_work.data_ptr()
            .unsafe_offset(vh_work.offset())
            .unsafe_bitcast[Float64]()
        )
        for cell in range(batch_count):
            var wbase = cell * m
            var mbase = 2 * cell * m * m
            for i in range(m):
                abs_w.ptr.unsafe_store(i, abs(w_ptr.unsafe_load(wbase + i)))
                perm.ptr.unsafe_store(i, i)
            sort_desc_with_perm(abs_w.ptr, perm.ptr, m)
            for j in range(m):
                var src = perm.ptr.unsafe_load(j)
                var wval = w_ptr.unsafe_load(wbase + src)
                var sgn = libm_copysign(1.0, wval)
                s_ptr.unsafe_store(wbase + j, abs_w.ptr.unsafe_load(j))
                for i in range(m):
                    var s_idx = mbase + 2 * (i * m + src)
                    var u_idx = mbase + 2 * (i * m + j)
                    var vh_idx = mbase + 2 * (j * m + i)
                    var re = vp.unsafe_load(s_idx)
                    var im = vp.unsafe_load(s_idx + 1)
                    up.unsafe_store(u_idx, re)
                    up.unsafe_store(u_idx + 1, im)
                    vhp.unsafe_store(vh_idx, re * sgn)
                    vhp.unsafe_store(vh_idx + 1, -im * sgn)

    _ = abs_w.count
    _ = perm.count
    _ = w_f64.size()
    _ = v_work.size()
    _ = u_work.size()
    _ = s_work.size()
    _ = vh_work.size()
    return SVDResult(
        cast_work(u_work, res_code),
        cast_work(s_work, real_code),
        cast_work(vh_work, res_code),
    )


def svd(
    a: NDArray, full_matrices: Bool = True, hermitian: Bool = False
) raises -> SVDResult:
    """Compute Singular Value Decomposition ``a = U @ diag(S) @ Vh``."""
    if hermitian:
        return _svd_hermitian_full(a)
    assert_stacked_2d(a)
    var res_code = common_type_1(a)
    var real_code = real_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var mu = m if full_matrices else k
    var nvh = n if full_matrices else k
    var batch = prefix_shape(a, nd - 2)
    var batch_count = shape_size(batch)

    var u_shape = batch.copy()
    u_shape.append(m)
    u_shape.append(mu)
    var s_shape = batch.copy()
    s_shape.append(k)
    var vh_shape = batch.copy()
    vh_shape.append(nvh)
    vh_shape.append(n)

    var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
    if batch_count == 0 or k == 0:
        var u_out = empty_result(u_shape, res_code)
        var s_out = empty_result(s_shape, real_code)
        var vh_out = empty_result(vh_shape, res_code)
        if batch_count > 0 and full_matrices:
            if m > 0 and mu == m:
                _fill_batched_identity(u_out, batch_count, m)
            if n > 0 and nvh == n:
                _fill_batched_identity(vh_out, batch_count, n)
        return SVDResult(u_out^, s_out^, vh_out^)

    if not array_all_finite(a):
        raise_svd_nonconvergence()

    var a_work = cast_work(a, work_code)
    var u_w = empty_result(u_shape, work_code)
    var s_w = empty_result(s_shape, DTypeCode.FLOAT64)
    var vh_w = empty_result(vh_shape, work_code)

    var bstrides = prefix_strides(a_work, nd - 2)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a_work.stride(nd - 2)
    var cs = a_work.stride(nd - 1)
    var s_buf = ScratchBuf[DType.float64](k)

    if not is_cplx:
        var a_buf = ScratchBuf[DType.float64](m * n)
        var u_buf = ScratchBuf[DType.float64](m * mu)
        var vh_buf = ScratchBuf[DType.float64](nvh * n)
        for cell in range(batch_count):
            var aoff = a_work.offset() + offset_at(index, bstrides, batch_ndim)
            copy_mat_in_real[DType.float64](
                a_work, aoff, m, n, rs, cs, a_buf.ptr
            )
            _svd_single_real(
                m,
                n,
                a_buf.ptr,
                True,
                full_matrices,
                u_buf.ptr,
                s_buf.ptr,
                vh_buf.ptr,
            )
            copy_mat_out_real[DType.float64](
                u_buf.ptr, m, mu, u_w, u_w.offset() + cell * m * mu * 8
            )
            copy_mat_out_real[DType.float64](
                s_buf.ptr, 1, k, s_w, s_w.offset() + cell * k * 8
            )
            copy_mat_out_real[DType.float64](
                vh_buf.ptr, nvh, n, vh_w, vh_w.offset() + cell * nvh * n * 8
            )
            if batch_ndim > 0:
                _ = advance_odometer(index, batch, batch_ndim)
        _ = a_buf.count
        _ = u_buf.count
        _ = vh_buf.count
    else:
        var a_buf = ScratchBuf[DType.float64](2 * m * n)
        var u_buf = ScratchBuf[DType.float64](2 * m * mu)
        var vh_buf = ScratchBuf[DType.float64](2 * nvh * n)
        for cell in range(batch_count):
            var aoff = a_work.offset() + offset_at(index, bstrides, batch_ndim)
            copy_mat_in_complex[DType.float64](
                a_work, aoff, m, n, rs, cs, a_buf.ptr
            )
            _svd_single_complex(
                m,
                n,
                a_buf.ptr,
                True,
                full_matrices,
                u_buf.ptr,
                s_buf.ptr,
                vh_buf.ptr,
            )
            copy_mat_out_complex[DType.float64](
                u_buf.ptr, m, mu, u_w, u_w.offset() + cell * m * mu * 16
            )
            copy_mat_out_real[DType.float64](
                s_buf.ptr, 1, k, s_w, s_w.offset() + cell * k * 8
            )
            copy_mat_out_complex[DType.float64](
                vh_buf.ptr, nvh, n, vh_w, vh_w.offset() + cell * nvh * n * 16
            )
            if batch_ndim > 0:
                _ = advance_odometer(index, batch, batch_ndim)
        _ = a_buf.count
        _ = u_buf.count
        _ = vh_buf.count
    _ = s_buf.count

    return SVDResult(
        cast_work(u_w, res_code),
        cast_work(s_w, real_code),
        cast_work(vh_w, res_code),
    )


def svdvals(x: NDArray, *, hermitian: Bool = False) raises -> NDArray:
    """Compute singular values of ``x`` sorted descending (``svd(..., compute_uv=False)``).
    """
    if hermitian:
        assert_stacked_square(x)
        var res_code = common_type_1(x)
        var real_code = real_type_code(res_code)
        var nd = x.ndim()
        var m = x.shape(nd - 1)
        var batch = prefix_shape(x, nd - 2)
        var batch_count = shape_size(batch)
        var s_shape = batch.copy()
        s_shape.append(m)
        if batch_count == 0 or m == 0:
            return empty_result(s_shape, real_code)
        if not array_all_finite(x):
            raise_svd_nonconvergence()
        var w = eigvalsh(x, UPLO="L")
        var w_f64 = cast_work(w, DTypeCode.FLOAT64)
        var s_f64 = empty_result(s_shape, DTypeCode.FLOAT64)
        var wp = (
            w_f64.data_ptr()
            .unsafe_offset(w_f64.offset())
            .unsafe_bitcast[Float64]()
        )
        var sp = (
            s_f64.data_ptr()
            .unsafe_offset(s_f64.offset())
            .unsafe_bitcast[Float64]()
        )
        var perm = IntScratch(m)
        var tmp = ScratchBuf[DType.float64](m)
        for cell in range(batch_count):
            var base = cell * m
            for i in range(m):
                tmp.ptr.unsafe_store(i, abs(wp.unsafe_load(base + i)))
                perm.ptr.unsafe_store(i, i)
            sort_desc_with_perm(tmp.ptr, perm.ptr, m)
            for i in range(m):
                sp.unsafe_store(base + i, tmp.ptr.unsafe_load(i))
        _ = perm.count
        _ = tmp.count
        _ = w_f64.size()
        _ = s_f64.size()
        return cast_work(s_f64, real_code)

    assert_stacked_2d(x)
    var res_code = common_type_1(x)
    var real_code = real_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var nd = x.ndim()
    var m = x.shape(nd - 2)
    var n = x.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(x, nd - 2)
    var batch_count = shape_size(batch)
    var s_shape = batch.copy()
    s_shape.append(k)
    if batch_count == 0 or k == 0:
        return empty_result(s_shape, real_code)
    if not array_all_finite(x):
        raise_svd_nonconvergence()

    var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
    var a_work = cast_work(x, work_code)
    var s_w = empty_result(s_shape, DTypeCode.FLOAT64)
    var bstrides = prefix_strides(a_work, nd - 2)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a_work.stride(nd - 2)
    var cs = a_work.stride(nd - 1)
    var s_buf = ScratchBuf[DType.float64](k)
    var dummy = ScratchBuf[DType.float64](2)

    if not is_cplx:
        var a_buf = ScratchBuf[DType.float64](m * n)
        for cell in range(batch_count):
            var aoff = a_work.offset() + offset_at(index, bstrides, batch_ndim)
            copy_mat_in_real[DType.float64](
                a_work, aoff, m, n, rs, cs, a_buf.ptr
            )
            _svd_single_real(
                m, n, a_buf.ptr, False, False, dummy.ptr, s_buf.ptr, dummy.ptr
            )
            copy_mat_out_real[DType.float64](
                s_buf.ptr, 1, k, s_w, s_w.offset() + cell * k * 8
            )
            if batch_ndim > 0:
                _ = advance_odometer(index, batch, batch_ndim)
        _ = a_buf.count
    else:
        var a_buf = ScratchBuf[DType.float64](2 * m * n)
        for cell in range(batch_count):
            var aoff = a_work.offset() + offset_at(index, bstrides, batch_ndim)
            copy_mat_in_complex[DType.float64](
                a_work, aoff, m, n, rs, cs, a_buf.ptr
            )
            _svd_single_complex(
                m, n, a_buf.ptr, False, False, dummy.ptr, s_buf.ptr, dummy.ptr
            )
            copy_mat_out_real[DType.float64](
                s_buf.ptr, 1, k, s_w, s_w.offset() + cell * k * 8
            )
            if batch_ndim > 0:
                _ = advance_odometer(index, batch, batch_ndim)
        _ = a_buf.count
    _ = s_buf.count
    _ = dummy.count
    return cast_work(s_w, real_code)


def _cond_svdvals(x: NDArray) raises -> NDArray:
    """Internal non-raising ``svdvals`` for ``cond`` (fills NaN on non-finite slices).
    """
    assert_stacked_2d(x)
    var res_code = common_type_1(x)
    var real_code = real_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var nd = x.ndim()
    var m = x.shape(nd - 2)
    var n = x.shape(nd - 1)
    var k = m if m < n else n
    var batch = prefix_shape(x, nd - 2)
    var batch_count = shape_size(batch)
    var s_shape = batch.copy()
    s_shape.append(k)
    if batch_count == 0 or k == 0:
        return empty_result(s_shape, real_code)

    var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
    var a_work = cast_work(x, work_code)
    var s_w = empty_result(s_shape, DTypeCode.FLOAT64)
    var bstrides = prefix_strides(a_work, nd - 2)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a_work.stride(nd - 2)
    var cs = a_work.stride(nd - 1)
    var s_buf = ScratchBuf[DType.float64](k)
    var dummy = ScratchBuf[DType.float64](2)

    if not is_cplx:
        var a_buf = ScratchBuf[DType.float64](m * n)
        for cell in range(batch_count):
            var aoff = a_work.offset() + offset_at(index, bstrides, batch_ndim)
            copy_mat_in_real[DType.float64](
                a_work, aoff, m, n, rs, cs, a_buf.ptr
            )
            if not ptr_all_finite[DType.float64](a_buf.ptr, m * n):
                for i in range(k):
                    s_buf.ptr.unsafe_store(i, NAN_F64)
            else:
                _svd_single_real(
                    m,
                    n,
                    a_buf.ptr,
                    False,
                    False,
                    dummy.ptr,
                    s_buf.ptr,
                    dummy.ptr,
                )
            copy_mat_out_real[DType.float64](
                s_buf.ptr, 1, k, s_w, s_w.offset() + cell * k * 8
            )
            if batch_ndim > 0:
                _ = advance_odometer(index, batch, batch_ndim)
        _ = a_buf.count
    else:
        var a_buf = ScratchBuf[DType.float64](2 * m * n)
        for cell in range(batch_count):
            var aoff = a_work.offset() + offset_at(index, bstrides, batch_ndim)
            copy_mat_in_complex[DType.float64](
                a_work, aoff, m, n, rs, cs, a_buf.ptr
            )
            if not ptr_all_finite[DType.float64](a_buf.ptr, 2 * m * n):
                for i in range(k):
                    s_buf.ptr.unsafe_store(i, NAN_F64)
            else:
                _svd_single_complex(
                    m,
                    n,
                    a_buf.ptr,
                    False,
                    False,
                    dummy.ptr,
                    s_buf.ptr,
                    dummy.ptr,
                )
            copy_mat_out_real[DType.float64](
                s_buf.ptr, 1, k, s_w, s_w.offset() + cell * k * 8
            )
            if batch_ndim > 0:
                _ = advance_odometer(index, batch, batch_ndim)
        _ = a_buf.count
    _ = s_buf.count
    _ = dummy.count
    return cast_work(s_w, real_code)


# ---------------------------------------------------------------------------
# Public API: pinv (scalar & NDArray rcond / rtol overloads)
# ---------------------------------------------------------------------------


def _dtype_finfo_eps(code: DTypeCode, name: String) raises -> Float64:
    """Return ``finfo(dtype).eps`` or raise NumPy's exact ``ValueError``."""
    if not is_inexact_code(code):
        raise value_error(
            String("data type dtype('", name, "') not compatible with finfo")
        )
    if code == DTypeCode.FLOAT16:
        return 0.0009765625
    if code == DTypeCode.FLOAT32 or code == DTypeCode.COMPLEX64:
        return EPS_F32
    return EPS_F64


def _pinv_core(
    a: NDArray,
    rcond_arr: NDArray,
    hermitian: Bool,
) raises -> NDArray:
    """Core Moore-Penrose pseudoinverse given a resolved ``float64`` ``rcond_arr``.
    """
    assert_stacked_2d(a)
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    if is_empty_2d(a):
        var out_sh = prefix_shape(a, nd - 2)
        out_sh.append(n)
        out_sh.append(m)
        return empty_result(out_sh, a.dtype().code)

    var res_code = common_type_1(a)
    var is_cplx = is_complex_code(res_code)
    var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64

    var a_batch = prefix_shape(a, nd - 2)
    var rc_work = cast_work(rcond_arr, DTypeCode.FLOAT64)
    var rc_shape = shape_of(rc_work)
    var bcast_opt = try_broadcast_shapes(a_batch, rc_shape)
    if not bcast_opt:
        raise value_error("rcond shape is not broadcastable with input batch")
    var out_batch = bcast_opt.value().copy()

    var out_shape = out_batch.copy()
    out_shape.append(n)
    out_shape.append(m)
    var batch_count = shape_size(out_batch)
    if batch_count == 0:
        return empty_result(out_shape, res_code)

    # Compute economy SVD of a (for complex: a^+ = V @ diag(s^+) @ U^H, i.e., Vh^H @ diag(s^+) @ U^H)
    var sv = svd(a, full_matrices=False, hermitian=hermitian)
    var u_w = cast_work(sv.U, work_code)
    var s_w = cast_work(sv.S, DTypeCode.FLOAT64)
    var vh_w = cast_work(sv.Vh, work_code)
    var k = m if m < n else n

    var out_w = empty_result(out_shape, work_code)
    var u_bstrides = batch_strides(
        a_batch, prefix_strides(u_w, nd - 2), out_batch
    )
    var s_bstrides = batch_strides(
        a_batch, prefix_strides(s_w, nd - 2), out_batch
    )
    var vh_bstrides = batch_strides(
        a_batch, prefix_strides(vh_w, nd - 2), out_batch
    )
    var rc_bstrides = batch_strides(rc_shape, strides_of(rc_work), out_batch)

    var batch_ndim = len(out_batch)
    var index = List[Int](length=batch_ndim, fill=0)

    if not is_cplx:
        var u_buf = ScratchBuf[DType.float64](m * k)
        var vh_buf = ScratchBuf[DType.float64](k * n)
        var s_buf = ScratchBuf[DType.float64](k)
        var out_buf = ScratchBuf[DType.float64](n * m)
        var u_rs = u_w.stride(nd - 2)
        var u_cs = u_w.stride(nd - 1)
        var vh_rs = vh_w.stride(nd - 2)
        var vh_cs = vh_w.stride(nd - 1)
        var s_s = s_w.stride(nd - 2)
        for cell in range(batch_count):
            var u_off = u_w.offset() + offset_at(index, u_bstrides, batch_ndim)
            var vh_off = vh_w.offset() + offset_at(
                index, vh_bstrides, batch_ndim
            )
            var s_off = s_w.offset() + offset_at(index, s_bstrides, batch_ndim)
            var rc_off = rc_work.offset() + offset_at(
                index, rc_bstrides, batch_ndim
            )
            var rc_val = (
                rc_work.data_ptr()
                .unsafe_offset(rc_off)
                .unsafe_bitcast[Float64]()
                .unsafe_load(0)
            )
            copy_mat_in_real[DType.float64](
                u_w, u_off, m, k, u_rs, u_cs, u_buf.ptr
            )
            copy_mat_in_real[DType.float64](
                vh_w, vh_off, k, n, vh_rs, vh_cs, vh_buf.ptr
            )
            var sp_base = s_w.data_ptr().unsafe_offset(s_off)
            var s_max: Float64 = 0.0
            for i in range(k):
                var si = (
                    sp_base.unsafe_offset(i * s_s)
                    .unsafe_bitcast[Float64]()
                    .unsafe_load(0)
                )
                s_buf.ptr.unsafe_store(i, si)
                if si > s_max:
                    s_max = si
            var cutoff = rc_val * s_max
            # Scale rows of Vh by s_inv (or 0 if s <= cutoff) -> Vh_scaled (k x n)
            for i in range(k):
                var si = s_buf.ptr.unsafe_load(i)
                var fac = (1.0 / si) if (si > cutoff and si > 0.0) else 0.0
                scal_real[DType.float64](
                    n, fac, vh_buf.ptr.unsafe_offset(i * n)
                )
            # pinv = Vh_scaled^T @ U^T (n x k) @ (k x m) -> (n x m)
            gemm_real[DType.float64](
                True,
                True,
                n,
                m,
                k,
                1.0,
                vh_buf.ptr,
                n,
                u_buf.ptr,
                k,
                0.0,
                out_buf.ptr,
                m,
            )
            copy_mat_out_real[DType.float64](
                out_buf.ptr, n, m, out_w, out_w.offset() + cell * n * m * 8
            )
            if batch_ndim > 0:
                _ = advance_odometer(index, out_batch, batch_ndim)
        _ = u_buf.count
        _ = vh_buf.count
        _ = s_buf.count
        _ = out_buf.count
    else:
        var u_buf = ScratchBuf[DType.float64](2 * m * k)
        var vh_buf = ScratchBuf[DType.float64](2 * k * n)
        var s_buf = ScratchBuf[DType.float64](k)
        var out_buf = ScratchBuf[DType.float64](2 * n * m)
        var u_rs = u_w.stride(nd - 2)
        var u_cs = u_w.stride(nd - 1)
        var vh_rs = vh_w.stride(nd - 2)
        var vh_cs = vh_w.stride(nd - 1)
        var s_s = s_w.stride(nd - 2)
        for cell in range(batch_count):
            var u_off = u_w.offset() + offset_at(index, u_bstrides, batch_ndim)
            var vh_off = vh_w.offset() + offset_at(
                index, vh_bstrides, batch_ndim
            )
            var s_off = s_w.offset() + offset_at(index, s_bstrides, batch_ndim)
            var rc_off = rc_work.offset() + offset_at(
                index, rc_bstrides, batch_ndim
            )
            var rc_val = (
                rc_work.data_ptr()
                .unsafe_offset(rc_off)
                .unsafe_bitcast[Float64]()
                .unsafe_load(0)
            )
            copy_mat_in_complex[DType.float64](
                u_w, u_off, m, k, u_rs, u_cs, u_buf.ptr
            )
            copy_mat_in_complex[DType.float64](
                vh_w, vh_off, k, n, vh_rs, vh_cs, vh_buf.ptr
            )
            var sp_base = s_w.data_ptr().unsafe_offset(s_off)
            var s_max: Float64 = 0.0
            for i in range(k):
                var si = (
                    sp_base.unsafe_offset(i * s_s)
                    .unsafe_bitcast[Float64]()
                    .unsafe_load(0)
                )
                s_buf.ptr.unsafe_store(i, si)
                if si > s_max:
                    s_max = si
            var cutoff = rc_val * s_max
            for i in range(k):
                var si = s_buf.ptr.unsafe_load(i)
                var fac = (1.0 / si) if (si > cutoff and si > 0.0) else 0.0
                scal_complex[DType.float64](
                    n, fac, 0.0, vh_buf.ptr.unsafe_offset(2 * i * n)
                )
            # pinv = Vh_scaled^H @ U^H -> (n x k) @ (k x m) = (n x m)
            gemm_complex[DType.float64](
                OP_H,
                OP_H,
                n,
                m,
                k,
                1.0,
                0.0,
                vh_buf.ptr,
                n,
                u_buf.ptr,
                k,
                0.0,
                0.0,
                out_buf.ptr,
                m,
            )
            copy_mat_out_complex[DType.float64](
                out_buf.ptr, n, m, out_w, out_w.offset() + cell * n * m * 16
            )
            if batch_ndim > 0:
                _ = advance_odometer(index, out_batch, batch_ndim)
        _ = u_buf.count
        _ = vh_buf.count
        _ = s_buf.count
        _ = out_buf.count

    _ = rc_work.size()
    _ = u_w.size()
    _ = s_w.size()
    _ = vh_w.size()
    return cast_work(out_w, res_code)


def _scalar_f64_array(val: Float64) raises -> NDArray:
    """Create a 0-D ``float64`` ``NDArray`` holding ``val``."""
    var arr = empty_result(List[Int](), DTypeCode.FLOAT64)
    arr.data_ptr().unsafe_offset(arr.offset()).unsafe_bitcast[
        Float64
    ]().unsafe_store(0, val)
    return arr^


def pinv(
    a: NDArray,
    rcond: Optional[Float64] = None,
    hermitian: Bool = False,
    *,
    rtol: Optional[Float64] = None,
    rtol_auto: Bool = False,
) raises -> NDArray:
    """Compute the Moore-Penrose pseudoinverse of a matrix stack."""
    if rcond and (rtol or rtol_auto):
        raise value_error("`rtol` and `rcond` can't be both set.")
    var rc_val: Float64
    if rtol_auto:
        var eps = _dtype_finfo_eps(a.dtype().code, a.dtype().name())
        assert_stacked_2d(a)
        var m = a.shape(a.ndim() - 2)
        var n = a.shape(a.ndim() - 1)
        rc_val = Float64(m if m >= n else n) * eps
    elif rtol:
        rc_val = rtol.value()
    elif rcond:
        rc_val = rcond.value()
    else:
        rc_val = 1e-15
    var rc_arr = _scalar_f64_array(rc_val)
    return _pinv_core(a, rc_arr, hermitian)


def pinv(a: NDArray, rcond: NDArray, hermitian: Bool = False) raises -> NDArray:
    """Compute Moore-Penrose pseudoinverse with array-valued broadcast ``rcond``.
    """
    return _pinv_core(a, rcond, hermitian)


def pinv(
    a: NDArray, *, rtol: NDArray, hermitian: Bool = False
) raises -> NDArray:
    """Compute Moore-Penrose pseudoinverse with array-valued broadcast ``rtol``.
    """
    return _pinv_core(a, rtol, hermitian)


# ---------------------------------------------------------------------------
# Public API: lstsq (strictly 2-D, matching NumPy 2.5.5)
# ---------------------------------------------------------------------------


def lstsq(
    a: NDArray, b: NDArray, rcond: Optional[Float64] = None
) raises -> LstsqResult:
    """Return the least-squares solution to a linear matrix equation ``a @ x = b``.
    """
    var is_1d = b.ndim() == 1
    var b2 = b
    if is_1d:
        var b_sh = List[Int]()
        b_sh.append(b.shape(0))
        b_sh.append(1)
        b2 = b.reshape(b_sh)
    assert_2d(a)
    assert_2d(b2)
    var m = a.shape(0)
    var n = a.shape(1)
    var m2 = b2.shape(0)
    var n_rhs = b2.shape(1)
    if m != m2:
        raise linalg_error("Incompatible dimensions")

    var res_code = common_type_2(a, b2)
    var real_code = real_type_code(res_code)
    var is_cplx = is_complex_code(res_code)
    var k = m if m < n else n

    var x_shape = List[Int]()
    x_shape.append(n)
    if not is_1d:
        x_shape.append(n_rhs)
    var s_shape = List[Int]()
    s_shape.append(k)

    # Empty cases matching NumPy 2.5.5 exactly
    if m == 0 or n == 0 or n_rhs == 0:
        var x_out = empty_result(x_shape, res_code)
        # Zero-fill x (e.g. (0, 3), (0,) -> zeros(3))
        var nbytes = x_out.size() * Int(x_out.dtype().itemsize)
        for i in range(nbytes):
            x_out.data_ptr().unsafe_offset(x_out.offset() + i).unsafe_store(
                0, UInt8(0)
            )
        var s_out = empty_result(s_shape, real_code)
        var rank_out = 0
        if k > 0 and m > 0 and n > 0:
            # n_rhs == 0: still compute singular values and rank of a!
            if not array_all_finite(a):
                raise_lstsq_nonconvergence()
            var sv_only = svdvals(a)
            s_out = cast_work(sv_only, real_code)
            var s_f64 = cast_work(sv_only, DTypeCode.FLOAT64)
            var sp = (
                s_f64.data_ptr()
                .unsafe_offset(s_f64.offset())
                .unsafe_bitcast[Float64]()
            )
            var s0 = sp.unsafe_load(0)
            var rc: Float64
            if rcond:
                var rv = rcond.value()
                rc = EPS_F64 if rv < 0.0 else rv
            else:
                rc = EPS_F64 * Float64(m if m >= n else n)
            var cut = rc * s0
            for i in range(k):
                if sp.unsafe_load(i) > cut:
                    rank_out += 1
            _ = s_f64.size()
        var res_shape = List[Int]()
        if n == 0 and m > 0 and n_rhs > 0:
            res_shape.append(n_rhs)
            var res_f64 = empty_result(res_shape, DTypeCode.FLOAT64)
            var bw = cast_work(
                b2, DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
            )
            var rp = (
                res_f64.data_ptr()
                .unsafe_offset(res_f64.offset())
                .unsafe_bitcast[Float64]()
            )
            for j in range(n_rhs):
                var ssq: Float64 = 0.0
                for i in range(m):
                    var off = bw.offset() + i * bw.stride(0) + j * bw.stride(1)
                    if not is_cplx:
                        var v = (
                            bw.data_ptr()
                            .unsafe_offset(off)
                            .unsafe_bitcast[Float64]()
                            .unsafe_load(0)
                        )
                        ssq += v * v
                    else:
                        var p = (
                            bw.data_ptr()
                            .unsafe_offset(off)
                            .unsafe_bitcast[Float64]()
                        )
                        var vr = p.unsafe_load(0)
                        var vi = p.unsafe_load(1)
                        ssq += vr * vr + vi * vi
                rp.unsafe_store(j, ssq)
            _ = bw.size()
            _ = res_f64.size()
            return LstsqResult(
                x_out^, cast_work(res_f64, real_code), rank_out, s_out^
            )
        res_shape.append(0)
        return LstsqResult(
            x_out^, empty_result(res_shape, real_code), rank_out, s_out^
        )

    if not array_all_finite(a):
        raise_lstsq_nonconvergence()

    var rc: Float64
    if rcond:
        var rv = rcond.value()
        rc = EPS_F64 if rv < 0.0 else rv
    else:
        rc = EPS_F64 * Float64(m if m >= n else n)

    var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
    var a_w = cast_work(a, work_code)
    var b_w = cast_work(b2, work_code)
    var s_buf = ScratchBuf[DType.float64](k)
    var x_w = empty_result(x_shape, work_code)
    var s_w = empty_result(s_shape, DTypeCode.FLOAT64)
    var rank = 0

    var res_shape = List[Int]()
    var res_w: NDArray

    if not is_cplx:
        var a_orig = ScratchBuf[DType.float64](m * n)
        var a_copy = ScratchBuf[DType.float64](m * n)
        var b_buf = ScratchBuf[DType.float64](m * n_rhs)
        copy_mat_in_real[DType.float64](
            a_w, a_w.offset(), m, n, a_w.stride(0), a_w.stride(1), a_orig.ptr
        )
        for idx in range(m * n):
            a_copy.ptr.unsafe_store(idx, a_orig.ptr.unsafe_load(idx))
        copy_mat_in_real[DType.float64](
            b_w,
            b_w.offset(),
            m,
            n_rhs,
            b_w.stride(0),
            b_w.stride(1),
            b_buf.ptr,
        )
        var c_buf = ScratchBuf[DType.float64](k * n_rhs)
        var vh_buf = ScratchBuf[DType.float64](k * n)
        if m > n and 5 * m >= 8 * n:
            # Fast Chan QR + direct Q^T B without materializing M x N U!
            var tau_qr = ScratchBuf[DType.float64](n)
            geqrf_real[DType.float64](m, n, a_copy.ptr, n, tau_qr.ptr)
            var b_qr = ScratchBuf[DType.float64](m * n_rhs)
            for idx in range(m * n_rhs):
                b_qr.ptr.unsafe_store(idx, b_buf.ptr.unsafe_load(idx))
            ormqr_left_real[DType.float64](
                True, m, n_rhs, n, a_copy.ptr, n, tau_qr.ptr, b_qr.ptr, n_rhs
            )
            var r_mat = ScratchBuf[DType.float64](n * n, zero=True)
            for i in range(n):
                for j in range(i, n):
                    r_mat.ptr.unsafe_store(
                        i * n + j, a_copy.ptr.unsafe_load(i * n + j)
                    )
            var ur = ScratchBuf[DType.float64](n * n)
            try:
                _svd_tall_real(
                    n, n, r_mat.ptr, True, True, ur.ptr, s_buf.ptr, vh_buf.ptr
                )
            except:
                raise_lstsq_nonconvergence()
            gemm_real[DType.float64](
                True,
                False,
                n,
                n_rhs,
                n,
                1.0,
                ur.ptr,
                n,
                b_qr.ptr,
                n_rhs,
                0.0,
                c_buf.ptr,
                n_rhs,
            )
            _ = ur.count
            _ = r_mat.count
            _ = b_qr.count
            _ = tau_qr.count
        else:
            var u_buf = ScratchBuf[DType.float64](m * k)
            try:
                _svd_single_real(
                    m,
                    n,
                    a_copy.ptr,
                    True,
                    False,
                    u_buf.ptr,
                    s_buf.ptr,
                    vh_buf.ptr,
                )
            except:
                raise_lstsq_nonconvergence()
            # c = U^T @ B (k x n_rhs)
            gemm_real[DType.float64](
                True,
                False,
                k,
                n_rhs,
                m,
                1.0,
                u_buf.ptr,
                k,
                b_buf.ptr,
                n_rhs,
                0.0,
                c_buf.ptr,
                n_rhs,
            )
            _ = u_buf.count
        var cutoff = rc * s_buf.ptr.unsafe_load(0)
        for i in range(k):
            if s_buf.ptr.unsafe_load(i) > cutoff:
                rank += 1
        # Scale rows i where s[i] > cutoff by 1/s[i], zero otherwise
        for i in range(k):
            var si = s_buf.ptr.unsafe_load(i)
            var fac = (1.0 / si) if (si > cutoff and si > 0.0) else 0.0
            scal_real[DType.float64](
                n_rhs, fac, c_buf.ptr.unsafe_offset(i * n_rhs)
            )
        # x = Vh^T @ c (n x n_rhs)
        var x_buf = ScratchBuf[DType.float64](n * n_rhs)
        gemm_real[DType.float64](
            True,
            False,
            n,
            n_rhs,
            k,
            1.0,
            vh_buf.ptr,
            n,
            c_buf.ptr,
            n_rhs,
            0.0,
            x_buf.ptr,
            n_rhs,
        )
        copy_mat_out_real[DType.float64](x_buf.ptr, n, n_rhs, x_w, x_w.offset())
        copy_mat_out_real[DType.float64](s_buf.ptr, 1, k, s_w, s_w.offset())

        if rank == n and m > n:
            res_shape.append(n_rhs)
            res_w = empty_result(res_shape, DTypeCode.FLOAT64)
            # Compute r = B - A @ X directly (avoids cancellation)
            gemm_real[DType.float64](
                False,
                False,
                m,
                n_rhs,
                n,
                -1.0,
                a_orig.ptr,
                n,
                x_buf.ptr,
                n_rhs,
                1.0,
                b_buf.ptr,
                n_rhs,
            )
            var rp = (
                res_w.data_ptr()
                .unsafe_offset(res_w.offset())
                .unsafe_bitcast[Float64]()
            )
            for j in range(n_rhs):
                var ssq: Float64 = 0.0
                for i in range(m):
                    var v = b_buf.ptr.unsafe_load(i * n_rhs + j)
                    ssq += v * v
                rp.unsafe_store(j, ssq)
            _ = res_w.size()
        else:
            res_shape.append(0)
            res_w = empty_result(res_shape, DTypeCode.FLOAT64)
        _ = x_buf.count
        _ = c_buf.count
        _ = vh_buf.count
        _ = b_buf.count
        _ = a_copy.count
        _ = a_orig.count
    else:
        var a_orig = ScratchBuf[DType.float64](2 * m * n)
        var a_copy = ScratchBuf[DType.float64](2 * m * n)
        var b_buf = ScratchBuf[DType.float64](2 * m * n_rhs)
        copy_mat_in_complex[DType.float64](
            a_w, a_w.offset(), m, n, a_w.stride(0), a_w.stride(1), a_orig.ptr
        )
        for idx in range(2 * m * n):
            a_copy.ptr.unsafe_store(idx, a_orig.ptr.unsafe_load(idx))
        copy_mat_in_complex[DType.float64](
            b_w,
            b_w.offset(),
            m,
            n_rhs,
            b_w.stride(0),
            b_w.stride(1),
            b_buf.ptr,
        )
        var u_buf = ScratchBuf[DType.float64](2 * m * k)
        var vh_buf = ScratchBuf[DType.float64](2 * k * n)
        try:
            _svd_single_complex(
                m, n, a_copy.ptr, True, False, u_buf.ptr, s_buf.ptr, vh_buf.ptr
            )
        except:
            raise_lstsq_nonconvergence()
        var cutoff = rc * s_buf.ptr.unsafe_load(0)
        for i in range(k):
            if s_buf.ptr.unsafe_load(i) > cutoff:
                rank += 1
        # c = U^H @ B (k x n_rhs)
        var c_buf = ScratchBuf[DType.float64](2 * k * n_rhs)
        gemm_complex[DType.float64](
            OP_H,
            OP_N,
            k,
            n_rhs,
            m,
            1.0,
            0.0,
            u_buf.ptr,
            k,
            b_buf.ptr,
            n_rhs,
            0.0,
            0.0,
            c_buf.ptr,
            n_rhs,
        )
        for i in range(k):
            var si = s_buf.ptr.unsafe_load(i)
            var fac = (1.0 / si) if (si > cutoff and si > 0.0) else 0.0
            scal_complex[DType.float64](
                n_rhs, fac, 0.0, c_buf.ptr.unsafe_offset(2 * i * n_rhs)
            )
        # x = Vh^H @ c (n x n_rhs)
        var x_buf = ScratchBuf[DType.float64](2 * n * n_rhs)
        gemm_complex[DType.float64](
            OP_H,
            OP_N,
            n,
            n_rhs,
            k,
            1.0,
            0.0,
            vh_buf.ptr,
            n,
            c_buf.ptr,
            n_rhs,
            0.0,
            0.0,
            x_buf.ptr,
            n_rhs,
        )
        copy_mat_out_complex[DType.float64](
            x_buf.ptr, n, n_rhs, x_w, x_w.offset()
        )
        copy_mat_out_real[DType.float64](s_buf.ptr, 1, k, s_w, s_w.offset())

        if rank == n and m > n:
            res_shape.append(n_rhs)
            res_w = empty_result(res_shape, DTypeCode.FLOAT64)
            gemm_complex[DType.float64](
                OP_N,
                OP_N,
                m,
                n_rhs,
                n,
                -1.0,
                0.0,
                a_orig.ptr,
                n,
                x_buf.ptr,
                n_rhs,
                1.0,
                0.0,
                b_buf.ptr,
                n_rhs,
            )
            var rp = (
                res_w.data_ptr()
                .unsafe_offset(res_w.offset())
                .unsafe_bitcast[Float64]()
            )
            for j in range(n_rhs):
                var ssq: Float64 = 0.0
                for i in range(m):
                    var idx = 2 * (i * n_rhs + j)
                    var vr = b_buf.ptr.unsafe_load(idx)
                    var vi = b_buf.ptr.unsafe_load(idx + 1)
                    ssq += vr * vr + vi * vi
                rp.unsafe_store(j, ssq)
            _ = res_w.size()
        else:
            res_shape.append(0)
            res_w = empty_result(res_shape, DTypeCode.FLOAT64)
        _ = x_buf.count
        _ = c_buf.count
        _ = u_buf.count
        _ = vh_buf.count
        _ = b_buf.count
        _ = a_copy.count
        _ = a_orig.count

    _ = s_buf.count
    return LstsqResult(
        cast_work(x_w, res_code),
        cast_work(res_w, real_code),
        rank,
        cast_work(s_w, real_code),
    )


# ---------------------------------------------------------------------------
# Public API: matrix_rank (scalar & NDArray tol / rtol overloads)
# ---------------------------------------------------------------------------


def _rank_0d_1d(a: NDArray) raises -> NDArray:
    """Rank of 0-D or 1-D array: ``1`` if any element is nonzero else ``0``."""
    var out = empty_result(List[Int](), DTypeCode.INT64)
    var n = a.size()
    var any_nz = False
    if n > 0:
        var is_cplx = is_complex_code(a.dtype().code)
        var work = cast_work(
            a, DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
        )
        if not work.flags_c():
            work = work.copy()
        var p = (
            work.data_ptr()
            .unsafe_offset(work.offset())
            .unsafe_bitcast[Float64]()
        )
        var count = 2 * n if is_cplx else n
        for i in range(count):
            if p.unsafe_load(i) != 0.0:
                any_nz = True
                break
        _ = work.size()
    out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[
        Int64
    ]().unsafe_store(0, Int64(1) if any_nz else Int64(0))
    _ = out.size()
    return out^


def _matrix_rank_core(
    a: NDArray,
    use_abs_tol: Bool,
    tol_arr: NDArray,
    hermitian: Bool,
) raises -> NDArray:
    """Core ``matrix_rank`` comparing singular values against absolute or relative tolerance.
    """
    if a.ndim() < 2:
        return _rank_0d_1d(a)
    var s = svdvals(a, hermitian=hermitian)
    var nd = a.ndim()
    var m = a.shape(nd - 2)
    var n = a.shape(nd - 1)
    var k = m if m < n else n
    var a_batch = prefix_shape(a, nd - 2)
    var t_work = cast_work(tol_arr, DTypeCode.FLOAT64)
    var t_shape = shape_of(t_work)
    var bcast_opt = try_broadcast_shapes(a_batch, t_shape)
    if not bcast_opt:
        raise value_error(
            "tol/rtol shape is not broadcastable with input batch"
        )
    var out_batch = bcast_opt.value().copy()
    var out = empty_result(out_batch, DTypeCode.INT64)
    var batch_count = shape_size(out_batch)
    if batch_count == 0:
        return out^

    var s_f64 = cast_work(s, DTypeCode.FLOAT64)
    var s_bstrides = batch_strides(
        a_batch, prefix_strides(s_f64, nd - 2), out_batch
    )
    var t_bstrides = batch_strides(t_shape, strides_of(t_work), out_batch)
    var s_stride = s_f64.stride(nd - 2) if k > 0 else 0
    var batch_ndim = len(out_batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var op = out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Int64]()

    for cell in range(batch_count):
        if k == 0:
            op.unsafe_store(cell, Int64(0))
        else:
            var s_off = s_f64.offset() + offset_at(
                index, s_bstrides, batch_ndim
            )
            var t_off = t_work.offset() + offset_at(
                index, t_bstrides, batch_ndim
            )
            var t_val = (
                t_work.data_ptr()
                .unsafe_offset(t_off)
                .unsafe_bitcast[Float64]()
                .unsafe_load(0)
            )
            var sp_base = s_f64.data_ptr().unsafe_offset(s_off)
            var s_max: Float64 = 0.0
            for i in range(k):
                var si = (
                    sp_base.unsafe_offset(i * s_stride)
                    .unsafe_bitcast[Float64]()
                    .unsafe_load(0)
                )
                if si > s_max:
                    s_max = si
            var cutoff = t_val if use_abs_tol else (s_max * t_val)
            var cnt: Int64 = 0
            for i in range(k):
                var si = (
                    sp_base.unsafe_offset(i * s_stride)
                    .unsafe_bitcast[Float64]()
                    .unsafe_load(0)
                )
                if si > cutoff:
                    cnt += 1
            op.unsafe_store(cell, cnt)
        if batch_ndim > 0:
            _ = advance_odometer(index, out_batch, batch_ndim)

    _ = s_f64.size()
    _ = t_work.size()
    _ = out.size()
    return out^


def matrix_rank(
    A: NDArray,
    tol: Optional[Float64] = None,
    hermitian: Bool = False,
    *,
    rtol: Optional[Float64] = None,
) raises -> NDArray:
    """Return matrix rank of array using SVD method (``int64`` ``NDArray``)."""
    if tol and rtol:
        raise value_error("`tol` and `rtol` can't be both set.")
    if A.ndim() < 2:
        return _rank_0d_1d(A)
    if tol:
        var t_arr = _scalar_f64_array(tol.value())
        return _matrix_rank_core(A, True, t_arr, hermitian)
    var r_val: Float64
    if rtol:
        r_val = rtol.value()
    else:
        var res_code = common_type_1(A)
        var s_code = real_type_code(res_code)
        var eps = EPS_F32 if s_code == DTypeCode.FLOAT32 else EPS_F64
        var m = A.shape(A.ndim() - 2)
        var n = A.shape(A.ndim() - 1)
        r_val = Float64(m if m >= n else n) * eps
    var r_arr = _scalar_f64_array(r_val)
    return _matrix_rank_core(A, False, r_arr, hermitian)


def matrix_rank(
    A: NDArray, tol: NDArray, hermitian: Bool = False
) raises -> NDArray:
    """Return matrix rank using array-valued broadcast absolute ``tol``."""
    if A.ndim() < 2:
        return _rank_0d_1d(A)
    return _matrix_rank_core(A, True, tol, hermitian)


def matrix_rank(
    A: NDArray, *, rtol: NDArray, hermitian: Bool = False
) raises -> NDArray:
    """Return matrix rank using array-valued broadcast relative ``rtol``."""
    if A.ndim() < 2:
        return _rank_0d_1d(A)
    return _matrix_rank_core(A, False, rtol, hermitian)
