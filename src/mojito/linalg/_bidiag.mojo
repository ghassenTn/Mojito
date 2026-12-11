"""Bidiagonal reduction (``DGEBRD``/``ZGEBRD``) and bidiagonal SVD kernels.

Implements:

* Givens rotations, AVX2 row rotation, and exact 2x2 SVD (``DLARTG``/``DLASV2``);
* Demmel-Kahan implicit zero-shift QR bidiagonal SVD (``DBDSQR``);
* Gu-Eisenstat divide-and-conquer bidiagonal SVD (``DBDSDC``) with secular root
  finding and Level-3 ``GEMM`` merges;
* Blocked Householder bidiagonalization (``DGEBRD``/``ZGEBRD``, ``NB = 32``).
"""

from std.math import abs, sqrt
from std.memory import Pointer

from mojito.linalg._blas_level3 import gemm_complex, gemm_real, nrm2_real
from mojito.linalg._common import (
    EPS_F64,
    OP_H,
    OP_N,
    IntScratch,
    ScratchBuf,
    dlapy2,
    libm_copysign,
    raise_svd_nonconvergence,
    sort_asc_with_perm,
    sort_desc_with_perm,
)
from mojito.linalg._qr import larfg_complex, larfg_real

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
