"""Singular Value Decomposition and SVD-derived solvers for ``mojito.linalg``.

Uses :mod:`mojito.linalg._bidiag` (blocked ``DGEBRD``/``ZGEBRD`` + ``DBDSQR`` /
``DBDSDC``) and :mod:`mojito.linalg._eigh` (Hermitian fast path) to provide
``svd``, ``svdvals``, ``pinv``, ``lstsq``, ``matrix_rank``, and internal
``_cond_svdvals`` for :mod:`mojito.linalg._norms`.
"""

from std.collections import List
from std.math import abs
from std.memory import Pointer

from mojito.array import NDArray
from mojito.dtype import DTypeCode
from mojito.iteration import shape_size, try_broadcast_shapes
from mojito.linalg._bidiag import (
    _bdsdc_square,
    _dbdsqr,
    _dgebrd,
    _zgebrd,
)
from mojito.linalg._blas_level3 import (
    gemm_complex,
    gemm_real,
    scal_complex,
    scal_real,
)
from mojito.linalg._common import (
    EPS_F32,
    EPS_F64,
    NAN_F64,
    OP_H,
    OP_N,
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
    common_type_1,
    common_type_2,
    copy_mat_in_complex,
    copy_mat_in_real,
    copy_mat_out_complex,
    copy_mat_out_real,
    empty_result,
    is_complex_code,
    is_empty_2d,
    is_inexact_code,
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
    sort_desc_with_perm,
    strides_of,
    value_error,
)
from mojito.linalg._eigh import eigh, eigvalsh
from mojito.linalg._qr import (
    geqrf_complex,
    geqrf_real,
    ormqr_left_real,
    unmqr_left_complex,
)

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
    var ptr = dst.data_ptr()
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

    var w_ptr = w_f64.data_ptr().unsafe_bitcast[Float64]()
    var s_ptr = s_work.data_ptr().unsafe_bitcast[Float64]()
    var abs_w = ScratchBuf[DType.float64](m)
    var perm = IntScratch(m)

    if not is_cplx:
        var vp = v_work.data_ptr().unsafe_bitcast[Float64]()
        var up = u_work.data_ptr().unsafe_bitcast[Float64]()
        var vhp = vh_work.data_ptr().unsafe_bitcast[Float64]()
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
        var vp = v_work.data_ptr().unsafe_bitcast[Float64]()
        var up = u_work.data_ptr().unsafe_bitcast[Float64]()
        var vhp = vh_work.data_ptr().unsafe_bitcast[Float64]()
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
        var wp = w_f64.data_ptr().unsafe_bitcast[Float64]()
        var sp = s_f64.data_ptr().unsafe_bitcast[Float64]()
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
                rc_work.buffer_ptr()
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
            var sp_base = s_w.buffer_ptr().unsafe_offset(s_off)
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
                rc_work.buffer_ptr()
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
            var sp_base = s_w.buffer_ptr().unsafe_offset(s_off)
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
    arr.data_ptr().unsafe_bitcast[Float64]().unsafe_store(0, val)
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
            x_out.data_ptr().unsafe_offset(i).unsafe_store(0, UInt8(0))
        var s_out = empty_result(s_shape, real_code)
        var rank_out = 0
        if k > 0 and m > 0 and n > 0:
            # n_rhs == 0: still compute singular values and rank of a!
            if not array_all_finite(a):
                raise_lstsq_nonconvergence()
            var sv_only = svdvals(a)
            s_out = cast_work(sv_only, real_code)
            var s_f64 = cast_work(sv_only, DTypeCode.FLOAT64)
            var sp = s_f64.data_ptr().unsafe_bitcast[Float64]()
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
            var rp = res_f64.data_ptr().unsafe_bitcast[Float64]()
            for j in range(n_rhs):
                var ssq: Float64 = 0.0
                for i in range(m):
                    var off = bw.offset() + i * bw.stride(0) + j * bw.stride(1)
                    if not is_cplx:
                        var v = (
                            bw.buffer_ptr()
                            .unsafe_offset(off)
                            .unsafe_bitcast[Float64]()
                            .unsafe_load(0)
                        )
                        ssq += v * v
                    else:
                        var p = (
                            bw.buffer_ptr()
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
            var rp = res_w.data_ptr().unsafe_bitcast[Float64]()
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
            var rp = res_w.data_ptr().unsafe_bitcast[Float64]()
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
        var p = work.data_ptr().unsafe_bitcast[Float64]()
        var count = 2 * n if is_cplx else n
        for i in range(count):
            if p.unsafe_load(i) != 0.0:
                any_nz = True
                break
        _ = work.size()
    out.data_ptr().unsafe_bitcast[Int64]().unsafe_store(
        0, Int64(1) if any_nz else Int64(0)
    )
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
    var op = out.data_ptr().unsafe_bitcast[Int64]()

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
                t_work.buffer_ptr()
                .unsafe_offset(t_off)
                .unsafe_bitcast[Float64]()
                .unsafe_load(0)
            )
            var sp_base = s_f64.buffer_ptr().unsafe_offset(s_off)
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
