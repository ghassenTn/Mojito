"""Blocked LU factorization with partial pivoting powering ``solve``, ``inv``, ``det``, ``slogdet``.

Uses Level-3 BLAS (``NB = 64``) panel factorization + AVX2 row swaps (``LASWP``)
+ blocked ``TRSM`` + ``GEMM`` Schur complement (``GETRF``), blocked triangular
inversion + right-solve (``TRTRI``/``GETRI``), and Float64 log-magnitude
accumulation for ``slogdet``/``det``.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.math import abs, sqrt
from std.memory import Pointer
from std.sys import size_of

from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.iteration import shape_size, shape_text, try_broadcast_shapes
from mojito.linalg._blas_level3 import (
    axpy_complex,
    axpy_real,
    gemm_complex,
    gemm_real,
    scal_complex,
    scal_real,
    swap_complex,
    swap_real,
    trsm_complex,
    trsm_real,
)
from mojito.linalg._common import (
    INF_F64,
    NAN_F64,
    OP_N,
    IntScratch,
    ScratchBuf,
    SlogdetResult,
    advance_odometer,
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
    is_inf_f64,
    is_nan_f64,
    libm_exp,
    libm_log,
    offset_at,
    prefix_shape,
    prefix_strides,
    raise_singular,
    real_type_code,
    scalar_is_nan,
    shape_of,
    value_error,
)
from mojito.scalar import store_complex_scalar, store_scalar


comptime _LU_NB: Int = 64


# ---------------------------------------------------------------------------
# Blocked Real LU: GETF2, LASWP, GETRF, GETRS, TRTRI, GETRI
# ---------------------------------------------------------------------------


def _laswp_real[
    dt: DType
](
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    col_start: Int,
    col_count: Int,
    k1: Int,
    k2: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
):
    """Apply row interchanges ``ipiv[k1..k2)`` to columns ``[col_start, col_start+col_count)``.
    """
    if col_count <= 0:
        return
    for k in range(k1, k2):
        var p = ipiv.unsafe_load(k)
        if p != k:
            swap_real[dt](
                col_count,
                a.unsafe_offset(k * lda + col_start),
                a.unsafe_offset(p * lda + col_start),
            )


def _getf2_real[
    dt: DType
](
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
    row_offset: Int,
) -> Int:
    """Unblocked panel LU with partial pivoting on ``m x n`` matrix ``A``."""
    var mn = m if m < n else n
    var info = 0
    for j in range(mn):
        # Pivot search in column j rows [j..m)
        var p = j
        var max_v = abs(a.unsafe_load(j * lda + j))
        var has_nan = scalar_is_nan[dt](max_v)
        if not has_nan:
            for i in range(j + 1, m):
                var v = abs(a.unsafe_load(i * lda + j))
                if scalar_is_nan[dt](v):
                    p = i
                    has_nan = True
                    break
                if v > max_v:
                    max_v = v
                    p = i
        ipiv.unsafe_store(row_offset + j, row_offset + p)
        var piv = a.unsafe_load(p * lda + j)
        if has_nan or piv != Scalar[dt](0):
            if p != j:
                swap_real[dt](
                    n, a.unsafe_offset(j * lda), a.unsafe_offset(p * lda)
                )
            var inv_piv = Scalar[dt](1) / piv
            for i in range(j + 1, m):
                a.unsafe_store(
                    i * lda + j, a.unsafe_load(i * lda + j) * inv_piv
                )
        elif info == 0:
            info = row_offset + j + 1
        var rem_cols = n - j - 1
        if rem_cols > 0:
            var u_row = a.unsafe_offset(j * lda + j + 1)
            for i in range(j + 1, m):
                var mult = a.unsafe_load(i * lda + j)
                if mult != Scalar[dt](0):
                    axpy_real[dt](
                        rem_cols,
                        -mult,
                        u_row,
                        a.unsafe_offset(i * lda + j + 1),
                    )
    return info


def getrf_real[
    dt: DType
](
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
) -> Int:
    """Blocked LU factorization ``P * A = L * U`` (``NB = 64``). Returns 0 or 1-based zero-pivot index.
    """
    var mn = m if m < n else n
    if mn <= 0:
        return 0
    if mn <= _LU_NB:
        return _getf2_real[dt](m, n, a, lda, ipiv, 0)
    var info = 0
    var j = 0
    while j < mn:
        var jb = _LU_NB if (mn - j) >= _LU_NB else (mn - j)
        var iinfo = _getf2_real[dt](
            m - j,
            jb,
            a.unsafe_offset(j * lda + j),
            lda,
            ipiv,
            j,
        )
        if info == 0 and iinfo > 0:
            info = iinfo
        # Apply pivots to columns left of panel
        if j > 0:
            _laswp_real[dt](a, lda, 0, j, j, j + jb, ipiv)
        var right_cols = n - j - jb
        if right_cols > 0:
            # Apply pivots to columns right of panel
            _laswp_real[dt](a, lda, j + jb, right_cols, j, j + jb, ipiv)
            # Compute U12: L11 * U12 = A12
            trsm_real[dt](
                True,
                True,
                False,
                True,
                jb,
                right_cols,
                Scalar[dt](1),
                a.unsafe_offset(j * lda + j),
                lda,
                a.unsafe_offset(j * lda + j + jb),
                lda,
            )
            # Update trailing submatrix A22 -= L21 * U12
            var rem_rows = m - j - jb
            if rem_rows > 0:
                gemm_real[dt](
                    False,
                    False,
                    rem_rows,
                    right_cols,
                    jb,
                    Scalar[dt](-1),
                    a.unsafe_offset((j + jb) * lda + j),
                    lda,
                    a.unsafe_offset(j * lda + j + jb),
                    lda,
                    Scalar[dt](1),
                    a.unsafe_offset((j + jb) * lda + j + jb),
                    lda,
                )
        j += jb
    return info


def getrs_real[
    dt: DType
](
    n: Int,
    nrhs: Int,
    lu: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldlu: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
):
    """Solve ``A * X = B`` in-place in ``B`` using LU factors from ``getrf_real``.
    """
    if n <= 0 or nrhs <= 0:
        return
    _laswp_real[dt](b, ldb, 0, nrhs, 0, n, ipiv)
    trsm_real[dt](
        True, True, False, True, n, nrhs, Scalar[dt](1), lu, ldlu, b, ldb
    )
    trsm_real[dt](
        True, False, False, False, n, nrhs, Scalar[dt](1), lu, ldlu, b, ldb
    )


def _trtri_upper_real_unblocked[
    dt: DType
](n: Int, a: Pointer[Scalar[dt], MutUntrackedOrigin], lda: Int):
    """Invert an upper-triangular ``n x n`` matrix in-place (unblocked)."""
    for j in range(n):
        var ajj = Scalar[dt](1) / a.unsafe_load(j * lda + j)
        a.unsafe_store(j * lda + j, ajj)
        # Update column j rows [0..j): A[0..j, j] = -ajj * (U[0..j, 0..j] * A[0..j, j])
        for i in range(j):
            var s = a.unsafe_load(i * lda + i) * a.unsafe_load(i * lda + j)
            for k in range(i + 1, j):
                s += a.unsafe_load(i * lda + k) * a.unsafe_load(k * lda + j)
            a.unsafe_store(i * lda + j, -ajj * s)


def _trtri_upper_real[
    dt: DType
](n: Int, a: Pointer[Scalar[dt], MutUntrackedOrigin], lda: Int):
    """Invert an upper-triangular ``n x n`` matrix in-place (blocked ``NB = 64``).
    """
    if n <= _LU_NB:
        _trtri_upper_real_unblocked[dt](n, a, lda)
        return
    var j = 0
    while j < n:
        var jb = _LU_NB if (n - j) >= _LU_NB else (n - j)
        if j > 0:
            # U12 <- -U11_inv * U12 * U22_inv using Level-3 GEMM on strictly upper tiles
            var tmp = ScratchBuf[dt](j * jb)
            var u12 = ScratchBuf[dt](j * jb)
            for r in range(j):
                var src = a.unsafe_offset(r * lda + j)
                var dst = u12.ptr.unsafe_offset(r * jb)
                for c in range(jb):
                    dst.unsafe_store(c, src.unsafe_load(c))
            var r0 = 0
            while r0 < j:
                var kb = _LU_NB if (j - r0) >= _LU_NB else (j - r0)
                # Diagonal upper-triangular kb x kb tile
                for dr in range(kb):
                    var rr = r0 + dr
                    var out_row = tmp.ptr.unsafe_offset(rr * jb)
                    var d0 = a.unsafe_load(rr * lda + rr)
                    var b_row0 = u12.ptr.unsafe_offset(rr * jb)
                    for c in range(jb):
                        out_row.unsafe_store(c, -d0 * b_row0.unsafe_load(c))
                    for dk in range(dr + 1, kb):
                        var kk = r0 + dk
                        var mult = -a.unsafe_load(rr * lda + kk)
                        if mult != Scalar[dt](0):
                            axpy_real[dt](
                                jb,
                                mult,
                                u12.ptr.unsafe_offset(kk * jb),
                                out_row,
                            )
                # Strictly upper off-diagonal tile via Level-3 GEMM
                var k_tail = j - (r0 + kb)
                if k_tail > 0:
                    gemm_real[dt](
                        False,
                        False,
                        kb,
                        jb,
                        k_tail,
                        Scalar[dt](-1),
                        a.unsafe_offset(r0 * lda + r0 + kb),
                        lda,
                        u12.ptr.unsafe_offset((r0 + kb) * jb),
                        jb,
                        Scalar[dt](1),
                        tmp.ptr.unsafe_offset(r0 * jb),
                        jb,
                    )
                r0 += kb
            for r in range(j):
                var dst = a.unsafe_offset(r * lda + j)
                var src = tmp.ptr.unsafe_offset(r * jb)
                for c in range(jb):
                    dst.unsafe_store(c, src.unsafe_load(c))
            _ = tmp.count
            _ = u12.count
            # Step 2: solve U12 * U22 = -U11_inv * U12 -> right TRSM
            trsm_real[dt](
                False,
                False,
                False,
                False,
                j,
                jb,
                Scalar[dt](1),
                a.unsafe_offset(j * lda + j),
                lda,
                a.unsafe_offset(j),
                lda,
            )
        _trtri_upper_real_unblocked[dt](jb, a.unsafe_offset(j * lda + j), lda)
        j += jb


def getri_real[
    dt: DType
](
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
):
    """Blocked matrix inverse ``A^{-1}`` in-place from ``getrf_real`` factors.
    """
    if n <= 0:
        return
    _trtri_upper_real[dt](n, a, lda)
    var nb = _LU_NB if n > _LU_NB else n
    var work = ScratchBuf[dt](n * nb)
    var wp = work.ptr
    # Sweep columns backwards in blocks of nb solving A_inv * L = U_inv
    var end = n
    while end > 0:
        var jb = nb if end >= nb else end
        var j = end - jb
        # Copy lower-trapezoidal L[:, j:j+jb] to work and zero strict lower of A
        for i in range(j, n):
            for c in range(jb):
                var gc = j + c
                if i > gc:
                    wp.unsafe_store(i * jb + c, a.unsafe_load(i * lda + gc))
                    a.unsafe_store(i * lda + gc, Scalar[dt](0))
                elif i == gc:
                    wp.unsafe_store(i * jb + c, Scalar[dt](1))
                else:
                    wp.unsafe_store(i * jb + c, Scalar[dt](0))
        var rem = n - j - jb
        if rem > 0:
            gemm_real[dt](
                False,
                False,
                n,
                jb,
                rem,
                Scalar[dt](-1),
                a.unsafe_offset(j + jb),
                lda,
                wp.unsafe_offset((j + jb) * jb),
                jb,
                Scalar[dt](1),
                a.unsafe_offset(j),
                lda,
            )
        trsm_real[dt](
            False,
            True,
            False,
            True,
            n,
            jb,
            Scalar[dt](1),
            wp.unsafe_offset(j * jb),
            jb,
            a.unsafe_offset(j),
            lda,
        )
        end = j
    _ = work.count
    # Apply reverse column interchanges in one cache-friendly row-major pass
    var perm = IntScratch(n)
    for j in range(n):
        perm.ptr.unsafe_store(j, j)
    for rev in range(n):
        var j = n - 1 - rev
        var p = ipiv.unsafe_load(j)
        if p != j:
            var t = perm.ptr.unsafe_load(j)
            perm.ptr.unsafe_store(j, perm.ptr.unsafe_load(p))
            perm.ptr.unsafe_store(p, t)
    var row_buf = ScratchBuf[dt](n)
    var rbp = row_buf.ptr
    for i in range(n):
        var arow = a.unsafe_offset(i * lda)
        for j in range(n):
            rbp.unsafe_store(j, arow.unsafe_load(perm.ptr.unsafe_load(j)))
        for j in range(n):
            arow.unsafe_store(j, rbp.unsafe_load(j))
    _ = row_buf.count
    _ = perm.count


# ---------------------------------------------------------------------------
# Blocked Complex LU: GETF2, LASWP, GETRF, GETRS, TRTRI, GETRI
# ---------------------------------------------------------------------------


def _laswp_complex[
    dt: DType
](
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    col_start: Int,
    col_count: Int,
    k1: Int,
    k2: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
):
    """Apply complex row interchanges ``ipiv[k1..k2)`` to ``col_count`` columns.
    """
    if col_count <= 0:
        return
    for k in range(k1, k2):
        var p = ipiv.unsafe_load(k)
        if p != k:
            swap_complex[dt](
                col_count,
                a.unsafe_offset(2 * (k * lda + col_start)),
                a.unsafe_offset(2 * (p * lda + col_start)),
            )


def _getf2_complex[
    dt: DType
](
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
    row_offset: Int,
) -> Int:
    """Unblocked complex panel LU with partial pivoting."""
    var mn = m if m < n else n
    var info = 0
    for j in range(mn):
        var p = j
        var idx0 = 2 * (j * lda + j)
        var max_v = abs(a.unsafe_load(idx0)) + abs(a.unsafe_load(idx0 + 1))
        var has_nan = scalar_is_nan[dt](max_v)
        if not has_nan:
            for i in range(j + 1, m):
                var idx = 2 * (i * lda + j)
                var v = abs(a.unsafe_load(idx)) + abs(a.unsafe_load(idx + 1))
                if scalar_is_nan[dt](v):
                    p = i
                    has_nan = True
                    break
                if v > max_v:
                    max_v = v
                    p = i
        ipiv.unsafe_store(row_offset + j, row_offset + p)
        var pidx = 2 * (p * lda + j)
        var pr = a.unsafe_load(pidx)
        var pi = a.unsafe_load(pidx + 1)
        if has_nan or pr != Scalar[dt](0) or pi != Scalar[dt](0):
            if p != j:
                swap_complex[dt](
                    n,
                    a.unsafe_offset(2 * j * lda),
                    a.unsafe_offset(2 * p * lda),
                )
            for i in range(j + 1, m):
                var idx = 2 * (i * lda + j)
                var q = cdiv[dt](
                    a.unsafe_load(idx), a.unsafe_load(idx + 1), pr, pi
                )
                a.unsafe_store(idx, q[0])
                a.unsafe_store(idx + 1, q[1])
        elif info == 0:
            info = row_offset + j + 1
        var rem_cols = n - j - 1
        if rem_cols > 0:
            var u_row = a.unsafe_offset(2 * (j * lda + j + 1))
            for i in range(j + 1, m):
                var midx = 2 * (i * lda + j)
                var mr = -a.unsafe_load(midx)
                var mi = -a.unsafe_load(midx + 1)
                if mr != Scalar[dt](0) or mi != Scalar[dt](0):
                    axpy_complex[dt](
                        rem_cols,
                        mr,
                        mi,
                        u_row,
                        a.unsafe_offset(2 * (i * lda + j + 1)),
                    )
    return info


def getrf_complex[
    dt: DType
](
    m: Int,
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
) -> Int:
    """Blocked complex LU factorization ``P * A = L * U`` (``NB = 64``)."""
    var mn = m if m < n else n
    if mn <= 0:
        return 0
    if mn <= _LU_NB:
        return _getf2_complex[dt](m, n, a, lda, ipiv, 0)
    var info = 0
    var j = 0
    while j < mn:
        var jb = _LU_NB if (mn - j) >= _LU_NB else (mn - j)
        var iinfo = _getf2_complex[dt](
            m - j,
            jb,
            a.unsafe_offset(2 * (j * lda + j)),
            lda,
            ipiv,
            j,
        )
        if info == 0 and iinfo > 0:
            info = iinfo
        if j > 0:
            _laswp_complex[dt](a, lda, 0, j, j, j + jb, ipiv)
        var right_cols = n - j - jb
        if right_cols > 0:
            _laswp_complex[dt](a, lda, j + jb, right_cols, j, j + jb, ipiv)
            trsm_complex[dt](
                True,
                True,
                OP_N,
                True,
                jb,
                right_cols,
                Scalar[dt](1),
                Scalar[dt](0),
                a.unsafe_offset(2 * (j * lda + j)),
                lda,
                a.unsafe_offset(2 * (j * lda + j + jb)),
                lda,
            )
            var rem_rows = m - j - jb
            if rem_rows > 0:
                gemm_complex[dt](
                    OP_N,
                    OP_N,
                    rem_rows,
                    right_cols,
                    jb,
                    Scalar[dt](-1),
                    Scalar[dt](0),
                    a.unsafe_offset(2 * ((j + jb) * lda + j)),
                    lda,
                    a.unsafe_offset(2 * (j * lda + j + jb)),
                    lda,
                    Scalar[dt](1),
                    Scalar[dt](0),
                    a.unsafe_offset(2 * ((j + jb) * lda + j + jb)),
                    lda,
                )
        j += jb
    return info


def getrs_complex[
    dt: DType
](
    n: Int,
    nrhs: Int,
    lu: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldlu: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
    b: Pointer[Scalar[dt], MutUntrackedOrigin],
    ldb: Int,
):
    """Solve complex ``A * X = B`` in-place from ``getrf_complex`` factors."""
    if n <= 0 or nrhs <= 0:
        return
    _laswp_complex[dt](b, ldb, 0, nrhs, 0, n, ipiv)
    trsm_complex[dt](
        True,
        True,
        OP_N,
        True,
        n,
        nrhs,
        Scalar[dt](1),
        Scalar[dt](0),
        lu,
        ldlu,
        b,
        ldb,
    )
    trsm_complex[dt](
        True,
        False,
        OP_N,
        False,
        n,
        nrhs,
        Scalar[dt](1),
        Scalar[dt](0),
        lu,
        ldlu,
        b,
        ldb,
    )


def _trtri_upper_complex_unblocked[
    dt: DType
](n: Int, a: Pointer[Scalar[dt], MutUntrackedOrigin], lda: Int):
    """Invert an upper-triangular complex ``n x n`` matrix in-place."""
    for j in range(n):
        var didx = 2 * (j * lda + j)
        var inv_d = cdiv[dt](
            Scalar[dt](1),
            Scalar[dt](0),
            a.unsafe_load(didx),
            a.unsafe_load(didx + 1),
        )
        a.unsafe_store(didx, inv_d[0])
        a.unsafe_store(didx + 1, inv_d[1])
        for i in range(j):
            var sr = Scalar[dt](0)
            var si = Scalar[dt](0)
            for k in range(i, j):
                var u_idx = 2 * (i * lda + k)
                var x_idx = 2 * (k * lda + j)
                var ur = a.unsafe_load(u_idx)
                var ui = a.unsafe_load(u_idx + 1)
                var xr = a.unsafe_load(x_idx)
                var xi = a.unsafe_load(x_idx + 1)
                sr += ur * xr - ui * xi
                si += ur * xi + ui * xr
            var out_idx = 2 * (i * lda + j)
            a.unsafe_store(out_idx, -(inv_d[0] * sr - inv_d[1] * si))
            a.unsafe_store(out_idx + 1, -(inv_d[0] * si + inv_d[1] * sr))


def getri_complex[
    dt: DType
](
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    ipiv: Pointer[Int, MutUntrackedOrigin],
):
    """Blocked complex matrix inverse ``A^{-1}`` in-place from ``getrf_complex``.
    """
    if n <= 0:
        return
    # Blocked TRTRI for upper triangular U
    var jb0 = 0
    while jb0 < n:
        var jb = _LU_NB if (n - jb0) >= _LU_NB else (n - jb0)
        if jb0 > 0:
            var tmp = ScratchBuf[dt](2 * jb0 * jb)
            for r in range(jb0):
                for c in range(jb):
                    var sr = Scalar[dt](0)
                    var si = Scalar[dt](0)
                    for k in range(r, jb0):
                        var u_idx = 2 * (r * lda + k)
                        var v_idx = 2 * (k * lda + jb0 + c)
                        var ur = a.unsafe_load(u_idx)
                        var ui = a.unsafe_load(u_idx + 1)
                        var vr = a.unsafe_load(v_idx)
                        var vi = a.unsafe_load(v_idx + 1)
                        sr += ur * vr - ui * vi
                        si += ur * vi + ui * vr
                    tmp.ptr.unsafe_store(2 * (r * jb + c), -sr)
                    tmp.ptr.unsafe_store(2 * (r * jb + c) + 1, -si)
            for r in range(jb0):
                for c in range(jb):
                    var tidx = 2 * (r * jb + c)
                    var aidx = 2 * (r * lda + jb0 + c)
                    a.unsafe_store(aidx, tmp.ptr.unsafe_load(tidx))
                    a.unsafe_store(aidx + 1, tmp.ptr.unsafe_load(tidx + 1))
            _ = tmp.count
            trsm_complex[dt](
                False,
                False,
                OP_N,
                False,
                jb0,
                jb,
                Scalar[dt](1),
                Scalar[dt](0),
                a.unsafe_offset(2 * (jb0 * lda + jb0)),
                lda,
                a.unsafe_offset(2 * jb0),
                lda,
            )
        _trtri_upper_complex_unblocked[dt](
            jb, a.unsafe_offset(2 * (jb0 * lda + jb0)), lda
        )
        jb0 += jb

    var nb = _LU_NB if n > _LU_NB else n
    var work = ScratchBuf[dt](2 * n * nb)
    var wp = work.ptr
    var end = n
    while end > 0:
        var jb = nb if end >= nb else end
        var j = end - jb
        for i in range(j, n):
            for c in range(jb):
                var gc = j + c
                var widx = 2 * (i * jb + c)
                if i > gc:
                    var aidx = 2 * (i * lda + gc)
                    wp.unsafe_store(widx, a.unsafe_load(aidx))
                    wp.unsafe_store(widx + 1, a.unsafe_load(aidx + 1))
                    a.unsafe_store(aidx, Scalar[dt](0))
                    a.unsafe_store(aidx + 1, Scalar[dt](0))
                elif i == gc:
                    wp.unsafe_store(widx, Scalar[dt](1))
                    wp.unsafe_store(widx + 1, Scalar[dt](0))
                else:
                    wp.unsafe_store(widx, Scalar[dt](0))
                    wp.unsafe_store(widx + 1, Scalar[dt](0))
        var rem = n - j - jb
        if rem > 0:
            gemm_complex[dt](
                OP_N,
                OP_N,
                n,
                jb,
                rem,
                Scalar[dt](-1),
                Scalar[dt](0),
                a.unsafe_offset(2 * (j + jb)),
                lda,
                wp.unsafe_offset(2 * (j + jb) * jb),
                jb,
                Scalar[dt](1),
                Scalar[dt](0),
                a.unsafe_offset(2 * j),
                lda,
            )
        trsm_complex[dt](
            False,
            True,
            OP_N,
            True,
            n,
            jb,
            Scalar[dt](1),
            Scalar[dt](0),
            wp.unsafe_offset(2 * j * jb),
            jb,
            a.unsafe_offset(2 * j),
            lda,
        )
        end = j
    _ = work.count
    for rev in range(n):
        var j = n - 1 - rev
        var p = ipiv.unsafe_load(j)
        if p != j:
            for i in range(n):
                var jidx = 2 * (i * lda + j)
                var pidx = 2 * (i * lda + p)
                var tr = a.unsafe_load(jidx)
                var ti = a.unsafe_load(jidx + 1)
                a.unsafe_store(jidx, a.unsafe_load(pidx))
                a.unsafe_store(jidx + 1, a.unsafe_load(pidx + 1))
                a.unsafe_store(pidx, tr)
                a.unsafe_store(pidx + 1, ti)


# ---------------------------------------------------------------------------
# Public API: solve
# ---------------------------------------------------------------------------


def _solve_broadcast_error(a: NDArray, b: NDArray, is_1d: Bool) raises:
    """Raise NumPy's exact ``solve`` remapped broadcast error."""
    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var text = String(
        "ValueError: operands could not be broadcast together with remapped "
        "shapes [original->remapped]: "
    )
    text += shape_text(shape_of(a))
    text += String("->(")
    for axis in range(a_ndim - 2):
        if axis > 0:
            text += String(",")
        text += String(a.shape(axis))
    if a_ndim > 2:
        text += String(",")
    text += String("newaxis,newaxis) ")
    text += shape_text(shape_of(b))
    text += String("->(")
    var b_batch_nd = 0 if is_1d else (b_ndim - 2)
    for axis in range(b_batch_nd):
        if axis > 0:
            text += String(",")
        text += String(b.shape(axis))
    if b_batch_nd > 0:
        text += String(",")
    text += String("newaxis)") if is_1d else String("newaxis,newaxis)")
    var req = List[Int]()
    req.append(a.shape(a_ndim - 2))
    if not is_1d:
        req.append(b.shape(b_ndim - 1))
    text += String("  and requested shape ")
    text += shape_text(req)
    raise Error(text)


def _solve_batched_real[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_bstrides: List[Int],
    imm b_bstrides: List[Int],
    m: Int,
    k: Int,
    is_1d: Bool,
) raises:
    """Batched real ``solve`` kernel."""
    comptime itemsize = Int(size_of[dt]())
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var a_rs = a.stride(a.ndim() - 2)
    var a_cs = a.stride(a.ndim() - 1)
    var b_rs = b.stride(0) if is_1d else b.stride(b.ndim() - 2)
    var b_cs = 0 if is_1d else b.stride(b.ndim() - 1)
    var a_buf = ScratchBuf[dt](m * m)
    var b_buf = ScratchBuf[dt](m * k)
    var ipiv = IntScratch(m)
    var slice_bytes = m * k * itemsize
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, a_bstrides, batch_ndim)
        var boff = b.offset() + offset_at(index, b_bstrides, batch_ndim)
        copy_mat_in_real[dt](a, aoff, m, m, a_rs, a_cs, a_buf.ptr)
        copy_mat_in_real[dt](b, boff, m, k, b_rs, b_cs, b_buf.ptr)
        var info = getrf_real[dt](m, m, a_buf.ptr, m, ipiv.ptr)
        if info > 0:
            raise_singular()
        getrs_real[dt](m, k, a_buf.ptr, m, ipiv.ptr, b_buf.ptr, k)
        copy_mat_out_real[dt](
            b_buf.ptr, m, k, out, out.offset() + cell * slice_bytes
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a_buf.count
    _ = b_buf.count
    _ = ipiv.count


def _solve_batched_complex[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_bstrides: List[Int],
    imm b_bstrides: List[Int],
    m: Int,
    k: Int,
    is_1d: Bool,
) raises:
    """Batched complex ``solve`` kernel."""
    comptime itemsize = 2 * Int(size_of[dt]())
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var a_rs = a.stride(a.ndim() - 2)
    var a_cs = a.stride(a.ndim() - 1)
    var b_rs = b.stride(0) if is_1d else b.stride(b.ndim() - 2)
    var b_cs = 0 if is_1d else b.stride(b.ndim() - 1)
    var a_buf = ScratchBuf[dt](2 * m * m)
    var b_buf = ScratchBuf[dt](2 * m * k)
    var ipiv = IntScratch(m)
    var slice_bytes = m * k * itemsize
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, a_bstrides, batch_ndim)
        var boff = b.offset() + offset_at(index, b_bstrides, batch_ndim)
        copy_mat_in_complex[dt](a, aoff, m, m, a_rs, a_cs, a_buf.ptr)
        copy_mat_in_complex[dt](b, boff, m, k, b_rs, b_cs, b_buf.ptr)
        var info = getrf_complex[dt](m, m, a_buf.ptr, m, ipiv.ptr)
        if info > 0:
            raise_singular()
        getrs_complex[dt](m, k, a_buf.ptr, m, ipiv.ptr, b_buf.ptr, k)
        copy_mat_out_complex[dt](
            b_buf.ptr, m, k, out, out.offset() + cell * slice_bytes
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a_buf.count
    _ = b_buf.count
    _ = ipiv.count


def solve(a: NDArray, b: NDArray) raises -> NDArray:
    """Solve the linear matrix equation ``a @ x = b`` (NumPy 2.5.5 semantics).
    """
    assert_stacked_square(a)
    var res_code = common_type_2(a, b)
    var m = a.shape(a.ndim() - 1)
    var is_1d = b.ndim() == 1
    if not is_1d and b.ndim() < 2:
        raise value_error(
            String(
                "solve: Input operand 1 does not have enough dimensions (has ",
                b.ndim(),
                ", gufunc core with signature (m,m),(m,n)->(m,n) requires 2)",
            )
        )
    var bm = b.shape(0) if is_1d else b.shape(b.ndim() - 2)
    if bm != m:
        if is_1d:
            raise value_error(
                String(
                    (
                        "solve1: Input operand 1 has a mismatch in its core"
                        " dimension 0, with gufunc signature (m,m),(m)->(m)"
                        " (size "
                    ),
                    bm,
                    " is different from ",
                    m,
                    ")",
                )
            )
        raise value_error(
            String(
                (
                    "solve: Input operand 1 has a mismatch in its core"
                    " dimension 0, with gufunc signature (m,m),(m,n)->(m,n)"
                    " (size "
                ),
                bm,
                " is different from ",
                m,
                ")",
            )
        )
    var k = 1 if is_1d else b.shape(b.ndim() - 1)
    var a_batch = prefix_shape(a, a.ndim() - 2)
    var b_batch = List[Int]() if is_1d else prefix_shape(b, b.ndim() - 2)
    var bcast = try_broadcast_shapes(a_batch, b_batch)
    if not bcast:
        _solve_broadcast_error(a, b, is_1d)
    var batch = bcast.value().copy()
    var out_shape = batch.copy()
    out_shape.append(m)
    if not is_1d:
        out_shape.append(k)
    var out = empty_result(out_shape, res_code)
    if out.size() == 0:
        return out^

    var a_work = cast_work(a, res_code)
    var b_work = cast_work(b, res_code)
    var a_bstrides = batch_strides(
        prefix_shape(a_work, a_work.ndim() - 2),
        prefix_strides(a_work, a_work.ndim() - 2),
        batch,
    )
    var b_bstrides = List[Int](length=len(batch), fill=0)
    if not is_1d:
        b_bstrides = batch_strides(
            prefix_shape(b_work, b_work.ndim() - 2),
            prefix_strides(b_work, b_work.ndim() - 2),
            batch,
        )

    if res_code == DTypeCode.FLOAT64:
        _solve_batched_real[DType.float64](
            a_work, b_work, out, batch, a_bstrides, b_bstrides, m, k, is_1d
        )
    elif res_code == DTypeCode.FLOAT32:
        _solve_batched_real[DType.float32](
            a_work, b_work, out, batch, a_bstrides, b_bstrides, m, k, is_1d
        )
    elif res_code == DTypeCode.COMPLEX128:
        _solve_batched_complex[DType.float64](
            a_work, b_work, out, batch, a_bstrides, b_bstrides, m, k, is_1d
        )
    else:
        _solve_batched_complex[DType.float32](
            a_work, b_work, out, batch, a_bstrides, b_bstrides, m, k, is_1d
        )
    return out^


# ---------------------------------------------------------------------------
# Public API: inv (plus internal non-raising inv_or_nan for cond)
# ---------------------------------------------------------------------------


def _inv_batched_real[
    dt: DType
](a: NDArray, mut out: NDArray, raise_on_singular: Bool) raises:
    """Batched real matrix inversion via blocked ``GETRF`` + ``GETRI``."""
    comptime itemsize = Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var buf = ScratchBuf[dt](m * m)
    var ipiv = IntScratch(m)
    var slice_bytes = m * m * itemsize
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        copy_mat_in_real[dt](a, aoff, m, m, rs, cs, buf.ptr)
        var info = getrf_real[dt](m, m, buf.ptr, m, ipiv.ptr)
        if info > 0:
            if raise_on_singular:
                raise_singular()
            for q in range(m * m):
                buf.ptr.unsafe_store(q, Scalar[dt](NAN_F64))
        else:
            getri_real[dt](m, buf.ptr, m, ipiv.ptr)
        copy_mat_out_real[dt](
            buf.ptr, m, m, out, out.offset() + cell * slice_bytes
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = buf.count
    _ = ipiv.count


def _inv_batched_complex[
    dt: DType
](a: NDArray, mut out: NDArray, raise_on_singular: Bool) raises:
    """Batched complex matrix inversion via blocked ``GETRF`` + ``GETRI``."""
    comptime itemsize = 2 * Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var buf = ScratchBuf[dt](2 * m * m)
    var ipiv = IntScratch(m)
    var slice_bytes = m * m * itemsize
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        copy_mat_in_complex[dt](a, aoff, m, m, rs, cs, buf.ptr)
        var info = getrf_complex[dt](m, m, buf.ptr, m, ipiv.ptr)
        if info > 0:
            if raise_on_singular:
                raise_singular()
            for q in range(2 * m * m):
                buf.ptr.unsafe_store(q, Scalar[dt](NAN_F64))
        else:
            getri_complex[dt](m, buf.ptr, m, ipiv.ptr)
        copy_mat_out_complex[dt](
            buf.ptr, m, m, out, out.offset() + cell * slice_bytes
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = buf.count
    _ = ipiv.count


def inv_internal(a: NDArray, raise_on_singular: Bool) raises -> NDArray:
    """Internal inverse driver supporting non-raising NaN-fill for ``cond``."""
    assert_stacked_square(a)
    var res_code = common_type_1(a)
    var out = empty_result(shape_of(a), res_code)
    if out.size() == 0:
        return out^
    var work = cast_work(a, res_code)
    if res_code == DTypeCode.FLOAT64:
        _inv_batched_real[DType.float64](work, out, raise_on_singular)
    elif res_code == DTypeCode.FLOAT32:
        _inv_batched_real[DType.float32](work, out, raise_on_singular)
    elif res_code == DTypeCode.COMPLEX128:
        _inv_batched_complex[DType.float64](work, out, raise_on_singular)
    else:
        _inv_batched_complex[DType.float32](work, out, raise_on_singular)
    return out^


def inv(a: NDArray) raises -> NDArray:
    """Compute the multiplicative inverse of a square matrix or stack of matrices.
    """
    return inv_internal(a, True)


# ---------------------------------------------------------------------------
# Public API: slogdet & det
# ---------------------------------------------------------------------------


def _slogdet_batched_real[
    dt: DType
](a: NDArray, mut sign_out: NDArray, mut log_out: NDArray):
    """Batched real ``slogdet`` via blocked ``GETRF`` with Float64 log sum."""
    comptime itemsize = Int(size_of[dt]())
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var buf = ScratchBuf[dt](m * m)
    var ipiv = IntScratch(m)
    var s_ptr = sign_out.data_ptr()
    var l_ptr = log_out.data_ptr()
    for cell in range(batch_count):
        var sgn: Float64 = 1.0
        var logd: Float64 = 0.0
        if m > 0:
            var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
            copy_mat_in_real[dt](a, aoff, m, m, rs, cs, buf.ptr)
            _ = getrf_real[dt](m, m, buf.ptr, m, ipiv.ptr)
            var swaps = 0
            for i in range(m):
                if ipiv.ptr.unsafe_load(i) != i:
                    swaps += 1
            if (swaps & 1) != 0:
                sgn = -1.0
            var is_zero = False
            var has_nan = False
            for i in range(m):
                var d = Float64(buf.ptr.unsafe_load(i * m + i))
                if is_nan_f64(d):
                    has_nan = True
                elif d == 0.0:
                    is_zero = True
                elif is_inf_f64(d):
                    # Inf pivot matches NumPy: finite*inf or 0*inf handled cleanly
                    if d < 0.0:
                        sgn = -sgn
                    logd += INF_F64
                else:
                    if d < 0.0:
                        sgn = -sgn
                    logd += libm_log(abs(d))
            if is_zero and not has_nan:
                sgn = 0.0
                logd = -INF_F64
            elif has_nan:
                logd = NAN_F64
        store_scalar[dt](
            s_ptr, sign_out.offset() + cell * itemsize, Scalar[dt](sgn)
        )
        store_scalar[dt](
            l_ptr, log_out.offset() + cell * itemsize, Scalar[dt](logd)
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = buf.count
    _ = ipiv.count
    _ = sign_out.size()
    _ = log_out.size()


def _slogdet_batched_complex[
    dt: DType
](a: NDArray, mut sign_out: NDArray, mut log_out: NDArray):
    """Batched complex ``slogdet`` via blocked ``GETRF`` with unit-circle sign.
    """
    comptime r_itemsize = Int(size_of[dt]())
    comptime c_itemsize = 2 * r_itemsize
    var nd = a.ndim()
    var m = a.shape(nd - 1)
    var batch = prefix_shape(a, nd - 2)
    var bstrides = prefix_strides(a, nd - 2)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var rs = a.stride(nd - 2)
    var cs = a.stride(nd - 1)
    var buf = ScratchBuf[dt](2 * m * m)
    var ipiv = IntScratch(m)
    var s_ptr = sign_out.data_ptr()
    var l_ptr = log_out.data_ptr()
    for cell in range(batch_count):
        var sr: Float64 = 1.0
        var si: Float64 = 0.0
        var logd: Float64 = 0.0
        if m > 0:
            var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
            copy_mat_in_complex[dt](a, aoff, m, m, rs, cs, buf.ptr)
            _ = getrf_complex[dt](m, m, buf.ptr, m, ipiv.ptr)
            var swaps = 0
            for i in range(m):
                if ipiv.ptr.unsafe_load(i) != i:
                    swaps += 1
            if (swaps & 1) != 0:
                sr = -1.0
            var is_zero = False
            var has_nan = False
            for i in range(m):
                var didx = 2 * (i * m + i)
                var dr = Float64(buf.ptr.unsafe_load(didx))
                var di = Float64(buf.ptr.unsafe_load(didx + 1))
                if is_nan_f64(dr) or is_nan_f64(di):
                    has_nan = True
                elif dr == 0.0 and di == 0.0:
                    is_zero = True
                else:
                    var mag = dlapy2(dr, di)
                    var ur = dr / mag
                    var ui = di / mag
                    var nsr = sr * ur - si * ui
                    var nsi = sr * ui + si * ur
                    sr = nsr
                    si = nsi
                    logd += libm_log(mag)
            if is_zero and not has_nan:
                sr = 0.0
                si = 0.0
                logd = -INF_F64
            elif has_nan:
                logd = NAN_F64
        store_complex_scalar[dt](
            s_ptr,
            sign_out.offset() + cell * c_itemsize,
            ComplexSIMD[dt, 1](Scalar[dt](sr), Scalar[dt](si)),
        )
        store_scalar[dt](
            l_ptr, log_out.offset() + cell * r_itemsize, Scalar[dt](logd)
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = buf.count
    _ = ipiv.count
    _ = sign_out.size()
    _ = log_out.size()


def slogdet(a: NDArray) raises -> SlogdetResult:
    """Compute the sign and natural logarithm of the determinant of ``a``."""
    assert_stacked_square(a)
    var res_code = common_type_1(a)
    var real_code = real_type_code(res_code)
    var batch = prefix_shape(a, a.ndim() - 2)
    var sign_out = empty_result(batch, res_code)
    var log_out = empty_result(batch, real_code)
    if sign_out.size() == 0:
        return SlogdetResult(sign_out^, log_out^)
    var work = cast_work(a, res_code)
    if res_code == DTypeCode.FLOAT64:
        _slogdet_batched_real[DType.float64](work, sign_out, log_out)
    elif res_code == DTypeCode.FLOAT32:
        _slogdet_batched_real[DType.float32](work, sign_out, log_out)
    elif res_code == DTypeCode.COMPLEX128:
        _slogdet_batched_complex[DType.float64](work, sign_out, log_out)
    else:
        _slogdet_batched_complex[DType.float32](work, sign_out, log_out)
    return SlogdetResult(sign_out^, log_out^)


def det(a: NDArray) raises -> NDArray:
    """Compute the determinant of a square matrix or stack of matrices."""
    var res = slogdet(a)
    var code = res.sign.dtype().code
    var out = empty_result(shape_of(res.sign), code)
    var n = out.size()
    if n == 0:
        return out^
    var sp = res.sign.data_ptr()
    var lp = res.logabsdet.data_ptr()
    var op = out.data_ptr()
    if code == DTypeCode.FLOAT64:
        var s = sp.unsafe_offset(res.sign.offset()).unsafe_bitcast[Float64]()
        var l = lp.unsafe_offset(res.logabsdet.offset()).unsafe_bitcast[
            Float64
        ]()
        var o = op.unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
        for i in range(n):
            var sv = s.unsafe_load(i)
            var lv = l.unsafe_load(i)
            if sv == 0.0 and not is_nan_f64(lv):
                o.unsafe_store(i, 0.0)
            else:
                o.unsafe_store(i, sv * libm_exp(lv))
    elif code == DTypeCode.FLOAT32:
        var s = sp.unsafe_offset(res.sign.offset()).unsafe_bitcast[Float32]()
        var l = lp.unsafe_offset(res.logabsdet.offset()).unsafe_bitcast[
            Float32
        ]()
        var o = op.unsafe_offset(out.offset()).unsafe_bitcast[Float32]()
        for i in range(n):
            var sv = Float64(s.unsafe_load(i))
            var lv = Float64(l.unsafe_load(i))
            if sv == 0.0 and not is_nan_f64(lv):
                o.unsafe_store(i, Float32(0.0))
            else:
                o.unsafe_store(i, Float32(sv * libm_exp(lv)))
    elif code == DTypeCode.COMPLEX128:
        var s = sp.unsafe_offset(res.sign.offset()).unsafe_bitcast[Float64]()
        var l = lp.unsafe_offset(res.logabsdet.offset()).unsafe_bitcast[
            Float64
        ]()
        var o = op.unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
        for i in range(n):
            var sr = s.unsafe_load(2 * i)
            var si = s.unsafe_load(2 * i + 1)
            var lv = l.unsafe_load(i)
            if sr == 0.0 and si == 0.0 and not is_nan_f64(lv):
                o.unsafe_store(2 * i, 0.0)
                o.unsafe_store(2 * i + 1, 0.0)
            else:
                var e = libm_exp(lv)
                o.unsafe_store(2 * i, sr * e)
                o.unsafe_store(2 * i + 1, si * e)
    else:
        var s = sp.unsafe_offset(res.sign.offset()).unsafe_bitcast[Float32]()
        var l = lp.unsafe_offset(res.logabsdet.offset()).unsafe_bitcast[
            Float32
        ]()
        var o = op.unsafe_offset(out.offset()).unsafe_bitcast[Float32]()
        for i in range(n):
            var sr = Float64(s.unsafe_load(2 * i))
            var si = Float64(s.unsafe_load(2 * i + 1))
            var lv = Float64(l.unsafe_load(i))
            if sr == 0.0 and si == 0.0 and not is_nan_f64(lv):
                o.unsafe_store(2 * i, Float32(0.0))
                o.unsafe_store(2 * i + 1, Float32(0.0))
            else:
                var e = libm_exp(lv)
                o.unsafe_store(2 * i, Float32(sr * e))
                o.unsafe_store(2 * i + 1, Float32(si * e))
    _ = res.sign.size()
    _ = res.logabsdet.size()
    _ = out.size()
    return out^
