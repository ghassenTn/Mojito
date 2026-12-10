"""Blocked Cholesky factorization (``POTRF``) for real SPD and complex HPD matrices.

Supports both ``upper=False`` (``A = L @ L.H``) and ``upper=True``
(``A = U.H @ U``) with Level-3 ``NB = 64`` panel updates via ``TRSM`` and
``SYRK``/``HERK``. Reads only the selected triangle and real diagonal parts,
strictly zeroes the opposite triangle, propagates active-triangle NaNs, and
raises ``LinAlgError: Matrix is not positive definite`` on non-SPD inputs.
"""

from std.collections import List
from std.memory import Pointer
from std.sys import size_of

from mojito.array import NDArray
from mojito.dtype import DTypeCode
from mojito.iteration import shape_size
from mojito.linalg._blas_level3 import (
    dot_vec_real,
    herk_complex,
    syrk_real,
    trsm_complex,
    trsm_real,
)
from mojito.linalg._common import (
    OP_H,
    ScratchBuf,
    advance_odometer,
    assert_stacked_square,
    cast_work,
    common_type_1,
    copy_mat_in_complex,
    copy_mat_in_real,
    copy_mat_out_complex,
    copy_mat_out_real,
    empty_result,
    offset_at,
    prefix_shape,
    prefix_strides,
    raise_nonposdef,
    scalar_is_inf,
    scalar_is_nan,
    scalar_sqrt,
    shape_of,
)


comptime _CHOL_NB: Int = 64


# ---------------------------------------------------------------------------
# Blocked Real POTRF (Lower & Upper)
# ---------------------------------------------------------------------------


def _potf2_lower_real[
    dt: DType
](n: Int, a: Pointer[Scalar[dt], MutUntrackedOrigin], lda: Int) raises:
    """Unblocked lower Cholesky ``A = L * L^T`` on an ``n x n`` diagonal tile.
    """
    for j in range(n):
        var row_j = a.unsafe_offset(j * lda)
        var s = row_j.unsafe_load(j) - dot_vec_real[dt](j, row_j, row_j)
        if not scalar_is_nan[dt](s):
            if s <= Scalar[dt](0) or scalar_is_inf[dt](s):
                raise_nonposdef()
        var ljj = scalar_sqrt[dt](s)
        row_j.unsafe_store(j, ljj)
        var inv_ljj = Scalar[dt](1) / ljj
        for i in range(j + 1, n):
            var row_i = a.unsafe_offset(i * lda)
            var dot_ij = dot_vec_real[dt](j, row_i, row_j)
            row_i.unsafe_store(j, (row_i.unsafe_load(j) - dot_ij) * inv_ljj)


def _potf2_upper_real[
    dt: DType
](n: Int, a: Pointer[Scalar[dt], MutUntrackedOrigin], lda: Int) raises:
    """Unblocked upper Cholesky ``A = U^T * U`` on an ``n x n`` diagonal tile.
    """
    for i in range(n):
        var s = a.unsafe_load(i * lda + i)
        for k in range(i):
            var uki = a.unsafe_load(k * lda + i)
            s -= uki * uki
        if not scalar_is_nan[dt](s):
            if s <= Scalar[dt](0) or scalar_is_inf[dt](s):
                raise_nonposdef()
        var uii = scalar_sqrt[dt](s)
        a.unsafe_store(i * lda + i, uii)
        var inv_uii = Scalar[dt](1) / uii
        for j in range(i + 1, n):
            var sum_ij = a.unsafe_load(i * lda + j)
            for k in range(i):
                sum_ij -= a.unsafe_load(k * lda + i) * a.unsafe_load(
                    k * lda + j
                )
            a.unsafe_store(i * lda + j, sum_ij * inv_uii)


def potrf_real[
    dt: DType
](
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    upper: Bool,
) raises:
    """Blocked real Cholesky factorization (``NB = 64``), zeroing opposite triangle.
    """
    if n <= 0:
        return
    if not upper:
        # Zero strict upper triangle upfront (ensures ignored NaNs never pollute output)
        for i in range(n):
            for j in range(i + 1, n):
                a.unsafe_store(i * lda + j, Scalar[dt](0))
        var j = 0
        while j < n:
            var jb = _CHOL_NB if (n - j) >= _CHOL_NB else (n - j)
            _potf2_lower_real[dt](jb, a.unsafe_offset(j * lda + j), lda)
            var rem = n - j - jb
            if rem > 0:
                # L21 * L11^T = A21
                trsm_real[dt](
                    False,
                    True,
                    True,
                    False,
                    rem,
                    jb,
                    Scalar[dt](1),
                    a.unsafe_offset(j * lda + j),
                    lda,
                    a.unsafe_offset((j + jb) * lda + j),
                    lda,
                )
                # A22 -= L21 * L21^T (lower triangle only)
                syrk_real[dt](
                    True,
                    False,
                    rem,
                    jb,
                    Scalar[dt](-1),
                    a.unsafe_offset((j + jb) * lda + j),
                    lda,
                    Scalar[dt](1),
                    a.unsafe_offset((j + jb) * lda + j + jb),
                    lda,
                )
            j += jb
    else:
        for i in range(n):
            for j in range(i):
                a.unsafe_store(i * lda + j, Scalar[dt](0))
        var j = 0
        while j < n:
            var jb = _CHOL_NB if (n - j) >= _CHOL_NB else (n - j)
            _potf2_upper_real[dt](jb, a.unsafe_offset(j * lda + j), lda)
            var rem = n - j - jb
            if rem > 0:
                # U11^T * U12 = A12
                trsm_real[dt](
                    True,
                    False,
                    True,
                    False,
                    jb,
                    rem,
                    Scalar[dt](1),
                    a.unsafe_offset(j * lda + j),
                    lda,
                    a.unsafe_offset(j * lda + j + jb),
                    lda,
                )
                # A22 -= U12^T * U12 (upper triangle only)
                syrk_real[dt](
                    False,
                    True,
                    rem,
                    jb,
                    Scalar[dt](-1),
                    a.unsafe_offset(j * lda + j + jb),
                    lda,
                    Scalar[dt](1),
                    a.unsafe_offset((j + jb) * lda + j + jb),
                    lda,
                )
            j += jb


# ---------------------------------------------------------------------------
# Blocked Complex POTRF (Lower & Upper, Hermitian positive definite)
# ---------------------------------------------------------------------------


def _potf2_lower_complex[
    dt: DType
](n: Int, a: Pointer[Scalar[dt], MutUntrackedOrigin], lda: Int) raises:
    """Unblocked lower complex Cholesky ``A = L * L^H``."""
    for j in range(n):
        var row_j = a.unsafe_offset(2 * j * lda)
        var s = row_j.unsafe_load(2 * j)  # real part of diagonal only
        for k in range(j):
            var lr = row_j.unsafe_load(2 * k)
            var li = row_j.unsafe_load(2 * k + 1)
            s -= lr * lr + li * li
        if not scalar_is_nan[dt](s):
            if s <= Scalar[dt](0) or scalar_is_inf[dt](s):
                raise_nonposdef()
        var ljj = scalar_sqrt[dt](s)
        row_j.unsafe_store(2 * j, ljj)
        row_j.unsafe_store(2 * j + 1, Scalar[dt](0))
        var inv_ljj = Scalar[dt](1) / ljj
        for i in range(j + 1, n):
            var row_i = a.unsafe_offset(2 * i * lda)
            var sr = row_i.unsafe_load(2 * j)
            var si = row_i.unsafe_load(2 * j + 1)
            for k in range(j):
                var ir = row_i.unsafe_load(2 * k)
                var ii = row_i.unsafe_load(2 * k + 1)
                var jr = row_j.unsafe_load(2 * k)
                var ji = -row_j.unsafe_load(2 * k + 1)  # conj(L[j, k])
                sr -= ir * jr - ii * ji
                si -= ir * ji + ii * jr
            row_i.unsafe_store(2 * j, sr * inv_ljj)
            row_i.unsafe_store(2 * j + 1, si * inv_ljj)


def _potf2_upper_complex[
    dt: DType
](n: Int, a: Pointer[Scalar[dt], MutUntrackedOrigin], lda: Int) raises:
    """Unblocked upper complex Cholesky ``A = U^H * U``."""
    for i in range(n):
        var s = a.unsafe_load(2 * (i * lda + i))
        for k in range(i):
            var idx = 2 * (k * lda + i)
            var ur = a.unsafe_load(idx)
            var ui = a.unsafe_load(idx + 1)
            s -= ur * ur + ui * ui
        if not scalar_is_nan[dt](s):
            if s <= Scalar[dt](0) or scalar_is_inf[dt](s):
                raise_nonposdef()
        var uii = scalar_sqrt[dt](s)
        a.unsafe_store(2 * (i * lda + i), uii)
        a.unsafe_store(2 * (i * lda + i) + 1, Scalar[dt](0))
        var inv_uii = Scalar[dt](1) / uii
        for j in range(i + 1, n):
            var out_idx = 2 * (i * lda + j)
            var sr = a.unsafe_load(out_idx)
            var si = a.unsafe_load(out_idx + 1)
            for k in range(i):
                var i1 = 2 * (k * lda + i)
                var i2 = 2 * (k * lda + j)
                var kr = a.unsafe_load(i1)
                var ki = -a.unsafe_load(i1 + 1)  # conj(U[k, i])
                var jr = a.unsafe_load(i2)
                var ji = a.unsafe_load(i2 + 1)
                sr -= kr * jr - ki * ji
                si -= kr * ji + ki * jr
            a.unsafe_store(out_idx, sr * inv_uii)
            a.unsafe_store(out_idx + 1, si * inv_uii)


def potrf_complex[
    dt: DType
](
    n: Int,
    a: Pointer[Scalar[dt], MutUntrackedOrigin],
    lda: Int,
    upper: Bool,
) raises:
    """Blocked complex Cholesky factorization (``NB = 64``)."""
    if n <= 0:
        return
    if not upper:
        for i in range(n):
            a.unsafe_store(2 * (i * lda + i) + 1, Scalar[dt](0))
            for j in range(i + 1, n):
                a.unsafe_store(2 * (i * lda + j), Scalar[dt](0))
                a.unsafe_store(2 * (i * lda + j) + 1, Scalar[dt](0))
        var j = 0
        while j < n:
            var jb = _CHOL_NB if (n - j) >= _CHOL_NB else (n - j)
            _potf2_lower_complex[dt](
                jb, a.unsafe_offset(2 * (j * lda + j)), lda
            )
            var rem = n - j - jb
            if rem > 0:
                trsm_complex[dt](
                    False,
                    True,
                    OP_H,
                    False,
                    rem,
                    jb,
                    Scalar[dt](1),
                    Scalar[dt](0),
                    a.unsafe_offset(2 * (j * lda + j)),
                    lda,
                    a.unsafe_offset(2 * ((j + jb) * lda + j)),
                    lda,
                )
                herk_complex[dt](
                    True,
                    False,
                    rem,
                    jb,
                    Scalar[dt](-1),
                    a.unsafe_offset(2 * ((j + jb) * lda + j)),
                    lda,
                    Scalar[dt](1),
                    a.unsafe_offset(2 * ((j + jb) * lda + j + jb)),
                    lda,
                )
            j += jb
    else:
        for i in range(n):
            a.unsafe_store(2 * (i * lda + i) + 1, Scalar[dt](0))
            for j in range(i):
                a.unsafe_store(2 * (i * lda + j), Scalar[dt](0))
                a.unsafe_store(2 * (i * lda + j) + 1, Scalar[dt](0))
        var j = 0
        while j < n:
            var jb = _CHOL_NB if (n - j) >= _CHOL_NB else (n - j)
            _potf2_upper_complex[dt](
                jb, a.unsafe_offset(2 * (j * lda + j)), lda
            )
            var rem = n - j - jb
            if rem > 0:
                trsm_complex[dt](
                    True,
                    False,
                    OP_H,
                    False,
                    jb,
                    rem,
                    Scalar[dt](1),
                    Scalar[dt](0),
                    a.unsafe_offset(2 * (j * lda + j)),
                    lda,
                    a.unsafe_offset(2 * (j * lda + j + jb)),
                    lda,
                )
                herk_complex[dt](
                    False,
                    True,
                    rem,
                    jb,
                    Scalar[dt](-1),
                    a.unsafe_offset(2 * (j * lda + j + jb)),
                    lda,
                    Scalar[dt](1),
                    a.unsafe_offset(2 * ((j + jb) * lda + j + jb)),
                    lda,
                )
            j += jb


# ---------------------------------------------------------------------------
# Public API: cholesky
# ---------------------------------------------------------------------------


def _cholesky_batched_real[
    dt: DType
](a: NDArray, mut out: NDArray, upper: Bool) raises:
    """Batched real Cholesky driver."""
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
    var slice_bytes = m * m * itemsize
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        copy_mat_in_real[dt](a, aoff, m, m, rs, cs, buf.ptr)
        potrf_real[dt](m, buf.ptr, m, upper)
        copy_mat_out_real[dt](
            buf.ptr, m, m, out, out.offset() + cell * slice_bytes
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = buf.count


def _cholesky_batched_complex[
    dt: DType
](a: NDArray, mut out: NDArray, upper: Bool) raises:
    """Batched complex Cholesky driver."""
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
    var slice_bytes = m * m * itemsize
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, bstrides, batch_ndim)
        copy_mat_in_complex[dt](a, aoff, m, m, rs, cs, buf.ptr)
        potrf_complex[dt](m, buf.ptr, m, upper)
        copy_mat_out_complex[dt](
            buf.ptr, m, m, out, out.offset() + cell * slice_bytes
        )
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = buf.count


def cholesky(a: NDArray, *, upper: Bool = False) raises -> NDArray:
    """Compute the lower (``upper=False``) or upper (``upper=True``) Cholesky factor.
    """
    assert_stacked_square(a)
    var res_code = common_type_1(a)
    var out = empty_result(shape_of(a), res_code)
    if out.size() == 0:
        return out^
    var work = cast_work(a, res_code)
    if res_code == DTypeCode.FLOAT64:
        _cholesky_batched_real[DType.float64](work, out, upper)
    elif res_code == DTypeCode.FLOAT32:
        _cholesky_batched_real[DType.float32](work, out, upper)
    elif res_code == DTypeCode.COMPLEX128:
        _cholesky_batched_complex[DType.float64](work, out, upper)
    else:
        _cholesky_batched_complex[DType.float32](work, out, upper)
    return out^
