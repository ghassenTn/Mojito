"""BLIS Level-2/3 BLAS (TRSM, SYRK/HERK, GEMV/SYMV/HEMV) and core products.

Re-exports Level-1 SIMD primitives and ``gemm_real`` / ``gemm_complex`` from
:mod:`mojito.linalg._microkernels` alongside blocked ``trsm``/``syrk``/``herk``,
Level-2 kernels, and the public ``dot``, ``matmul``, ``vecdot``, ``trace_core``
and ``trace`` entrypoints.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.memory import Pointer
from std.sys import align_of, size_of

from mojito.array import NDArray, copyto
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
    ScratchBuf,
    advance_odometer,
    batch_strides,
    cast_work,
    cdiv,
    copy_mat_in_complex,
    copy_mat_in_real,
    empty_result,
    offset_at,
    prefix_shape,
    prefix_strides,
    shape_of,
)
from mojito.linalg._microkernels import (
    _SYRK_NB,
    _TRSM_NB,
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
    swap_complex,
    swap_real,
    symv_real,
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
                and Int(a.data_ptr()) % itemsize == 0
                and Int(b.data_ptr()) % itemsize == 0
            ):
                gemm_real[dt](
                    False,
                    False,
                    a_outer,
                    n_count,
                    k_count,
                    Scalar[dt](1),
                    a.data_ptr().unsafe_bitcast[Scalar[dt]](),
                    k_count,
                    b.data_ptr().unsafe_bitcast[Scalar[dt]](),
                    n_count,
                    Scalar[dt](0),
                    out.data_ptr().unsafe_bitcast[Scalar[dt]](),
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
    var a_ptr = a.buffer_ptr()
    var b_ptr = b.buffer_ptr()
    var out_ptr = out.buffer_ptr()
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
            a.data_ptr().unsafe_bitcast[Scalar[dt]](),
            k_count,
            b.data_ptr().unsafe_bitcast[Scalar[dt]](),
            n_count,
            Scalar[dt](0),
            Scalar[dt](0),
            out.data_ptr().unsafe_bitcast[Scalar[dt]](),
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
    var a_ptr = a.buffer_ptr()
    var b_ptr = b.buffer_ptr()
    var out_ptr = out.buffer_ptr()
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
            var out_base_ptr = out.buffer_ptr()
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
                if a_fast and (Int(a.buffer_ptr()) + abase) % itemsize == 0:
                    a_ptr_s = (
                        a.buffer_ptr()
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
                if b_fast and (Int(b.buffer_ptr()) + bbase) % itemsize == 0:
                    b_ptr_s = (
                        b.buffer_ptr()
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

    var a_ptr = a.buffer_ptr()
    var b_ptr = b.buffer_ptr()
    var out_ptr = out.buffer_ptr()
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
        var out_base_ptr = out.buffer_ptr()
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

    var a_ptr = a.buffer_ptr()
    var b_ptr = b.buffer_ptr()
    var out_ptr = out.buffer_ptr()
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
    var a_ptr = a.buffer_ptr()
    var b_ptr = b.buffer_ptr()
    var out_ptr = out.buffer_ptr()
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
    var a_ptr = a.buffer_ptr()
    var b_ptr = b.buffer_ptr()
    var out_ptr = out.buffer_ptr()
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
