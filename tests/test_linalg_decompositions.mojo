"""LA-2 spectral decompositions & SVD-derived solvers unit test suite.

Covers ``eigh``, ``eigvalsh`` (both ``STEQR`` and Cuppen ``STEDC`` across
``N=64 <-> 65``), ``eig``, ``eigvals``, ``svd``, ``svdvals`` (``DBDSQR``,
``DBDSDC`` across ``N=32 <-> 33``, Chan R-SVD ``M >= 1.6 N``, ``hermitian=True``),
``pinv``, ``lstsq``, ``matrix_rank``, and ``cond``.
"""

from std.collections import List
from std.math import abs, sqrt
from std.testing import TestSuite, assert_equal, assert_true

import mojito as mj
from mojito.array import NDArray, empty, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.linalg import (
    cond,
    det,
    eig,
    eigh,
    eigvals,
    eigvalsh,
    lstsq,
    matmul,
    matrix_rank,
    norm,
    pinv,
    svd,
    svdvals,
    trace,
)
from mojito.random import default_rng


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F32 = DTypeDesc(DTypeCode.FLOAT32)
comptime F16 = DTypeDesc(DTypeCode.FLOAT16)
comptime C128 = DTypeDesc(DTypeCode.COMPLEX128)
comptime C64 = DTypeDesc(DTypeCode.COMPLEX64)
comptime I32 = DTypeDesc(DTypeCode.INT32)
comptime I64 = DTypeDesc(DTypeCode.INT64)


def _sh1(a: Int) -> List[Int]:
    return [a]


def _sh2(a: Int, b: Int) -> List[Int]:
    return [a, b]


def _sh3(a: Int, b: Int, c: Int) -> List[Int]:
    return [a, b, c]


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var out = empty([len(vals)], F64)
    var p = out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = out.size()
    return out^


def _make_cplx(re: NDArray, im: NDArray) raises -> NDArray:
    """Combine two same-shape C-contiguous ``float64`` arrays into ``complex128``.
    """
    var sh = List[Int]()
    for d in range(re.ndim()):
        sh.append(re.shape(d))
    var out = empty(sh, C128)
    var r = re.copy()
    var i_arr = im.copy()
    var rp = r.data_ptr().unsafe_offset(r.offset()).unsafe_bitcast[Float64]()
    var ip = (
        i_arr.data_ptr().unsafe_offset(i_arr.offset()).unsafe_bitcast[Float64]()
    )
    var op = (
        out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    )
    for k in range(out.size()):
        op.unsafe_store(2 * k, rp.unsafe_load(k))
        op.unsafe_store(2 * k + 1, ip.unsafe_load(k))
    _ = r.size()
    _ = i_arr.size()
    _ = out.size()
    return out^


def _conj_t(a: NDArray) raises -> NDArray:
    """Return conjugate transpose of a 2-D real or complex matrix."""
    var m = a.shape(0)
    var n = a.shape(1)
    var code = a.dtype().code
    if code == DTypeCode.FLOAT64 or code == DTypeCode.FLOAT32:
        return a.transpose([1, 0]).copy()
    var work = a.astype(C128)
    if not work.flags_c():
        work = work.copy()
    var out = empty([n, m], C128)
    var sp = (
        work.data_ptr().unsafe_offset(work.offset()).unsafe_bitcast[Float64]()
    )
    var dp = (
        out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    )
    for i in range(m):
        for j in range(n):
            var s = 2 * (i * n + j)
            var d = 2 * (j * m + i)
            dp.unsafe_store(d, sp.unsafe_load(s))
            dp.unsafe_store(d + 1, -sp.unsafe_load(s + 1))
    _ = work.size()
    _ = out.size()
    if code == DTypeCode.COMPLEX64:
        return out.astype(C64)
    return out^


def _diag_mat(v: NDArray, code: DTypeCode) raises -> NDArray:
    """Build 2-D diagonal matrix of dtype ``code`` from 1-D vector ``v``."""
    var n = v.shape(0)
    var out = empty([n, n], DTypeDesc(code))
    var nbytes = out.size() * Int(out.dtype().itemsize)
    for b in range(nbytes):
        out.data_ptr().unsafe_offset(out.offset() + b).unsafe_store(0, UInt8(0))
    if code == DTypeCode.FLOAT64:
        var vw = v.astype(F64).copy()
        var vp = (
            vw.data_ptr().unsafe_offset(vw.offset()).unsafe_bitcast[Float64]()
        )
        var op = (
            out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
        )
        for i in range(n):
            op.unsafe_store(i * n + i, vp.unsafe_load(i))
        _ = vw.size()
    elif code == DTypeCode.COMPLEX128:
        var vw = v.astype(C128).copy()
        var vp = (
            vw.data_ptr().unsafe_offset(vw.offset()).unsafe_bitcast[Float64]()
        )
        var op = (
            out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
        )
        for i in range(n):
            op.unsafe_store(2 * (i * n + i), vp.unsafe_load(2 * i))
            op.unsafe_store(2 * (i * n + i) + 1, vp.unsafe_load(2 * i + 1))
        _ = vw.size()
    _ = out.size()
    return out^


def _frob(a: NDArray) raises -> Float64:
    return norm(a).item_as[DType.float64]()


def test_eigh_and_eigvalsh_small_and_stedc() raises:
    """Verify ``eigh`` and ``eigvalsh`` across STEQR (<=64), STEDC (>64), L/U, real & complex.
    """
    var rng = default_rng(1101)
    # 1. Real symmetric across STEQR & Cuppen STEDC boundary
    for n in [1, 2, 5, 16, 64, 65, 96]:
        var g = rng.standard_normal(_sh2(n, n))
        var a = g + g.transpose([1, 0])
        var na = _frob(a) + 1.0
        for uplo in ["L", "U"]:
            var res = eigh(a, UPLO=uplo)
            assert_equal(res.eigenvalues.shape(0), n)
            assert_equal(res.eigenvectors.shape(0), n)
            assert_equal(res.eigenvectors.shape(1), n)
            # Ascending order
            for i in range(n - 1):
                assert_true(
                    res.eigenvalues.item_as[DType.float64](i)
                    <= res.eigenvalues.item_as[DType.float64](i + 1) + 1e-12
                )
            # Residual ||A V - V diag(w)||_F / ||A||_F
            var av = matmul(a, res.eigenvectors)
            var vd = matmul(
                res.eigenvectors, _diag_mat(res.eigenvalues, DTypeCode.FLOAT64)
            )
            var rel_res = _frob(av - vd) / na
            assert_true(
                rel_res < 1e-11,
                String(
                    "eigh real residual failed n=",
                    n,
                    " uplo=",
                    uplo,
                    " err=",
                    rel_res,
                ),
            )
            # Orthogonality ||V^T V - I||_F
            var orth = _frob(
                matmul(res.eigenvectors.transpose([1, 0]), res.eigenvectors)
                - mj.eye(n)
            )
            assert_true(
                orth < 1e-11,
                String(
                    "eigh real orth failed n=", n, " uplo=", uplo, " err=", orth
                ),
            )
            # eigvalsh parity
            var w_only = eigvalsh(a, UPLO=uplo)
            var w_diff = _frob(w_only - res.eigenvalues) / na
            assert_true(w_diff < 1e-12)

    # 2. Repeated eigenvalues (triggers heavy Cuppen deflation!)
    var rep_vals = _arr_f64([5.0, 2.0, 5.0, 2.0, 2.0, 5.0, 0.0, 0.0])
    var q_rep = mj.linalg.qr(rng.standard_normal(_sh2(8, 8))).Q
    var a_rep = matmul(
        matmul(q_rep, _diag_mat(rep_vals, DTypeCode.FLOAT64)),
        q_rep.transpose([1, 0]),
    )
    var r_rep = eigh(a_rep)
    var expected_rep = _arr_f64([0.0, 0.0, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0])
    assert_true(_frob(r_rep.eigenvalues - expected_rep) < 1e-12)
    assert_true(
        _frob(
            matmul(r_rep.eigenvectors.transpose([1, 0]), r_rep.eigenvectors)
            - mj.eye(8)
        )
        < 1e-12
    )

    # 3. Complex Hermitian across STEQR & STEDC boundary (L and U)
    for n in [1, 4, 16, 65]:
        var gr = rng.standard_normal(_sh2(n, n))
        var gi = rng.standard_normal(_sh2(n, n))
        var g = _make_cplx(gr, gi)
        var h = g + _conj_t(g)
        var nh = _frob(h) + 1.0
        for uplo in ["L", "U"]:
            var res = eigh(h, UPLO=uplo)
            assert_equal(res.eigenvalues.dtype().name(), "float64")
            assert_equal(res.eigenvectors.dtype().name(), "complex128")
            var av = matmul(h, res.eigenvectors)
            var vd = matmul(
                res.eigenvectors,
                _diag_mat(res.eigenvalues, DTypeCode.COMPLEX128),
            )
            var rel_res = _frob(av - vd) / nh
            assert_true(
                rel_res < 1e-11,
                String(
                    "eigh cplx residual failed n=",
                    n,
                    " uplo=",
                    uplo,
                    " err=",
                    rel_res,
                ),
            )
            var eye_c = mj.eye(n).astype(C128)
            var unit = _frob(
                matmul(_conj_t(res.eigenvectors), res.eigenvectors) - eye_c
            )
            assert_true(
                unit < 1e-11,
                String(
                    "eigh cplx unit failed n=", n, " uplo=", uplo, " err=", unit
                ),
            )
            var w_only = eigvalsh(h, UPLO=uplo)
            assert_true(_frob(w_only - res.eigenvalues) / nh < 1e-12)

    # 4. Ignored opposite triangle NaN + batched + float32 + empty 0x0
    var nan_v = Float64(0.0) / Float64(0.0)
    var tri = _arr_f64([3.0, nan_v, 1.0, 2.0]).reshape([2, 2])
    var r_tri = eigh(tri, UPLO="L")
    assert_true(
        abs(r_tri.eigenvalues.item_as[DType.float64](0) - (2.5 - sqrt(1.25)))
        < 1e-12
    )
    assert_true(
        abs(r_tri.eigenvalues.item_as[DType.float64](1) - (2.5 + sqrt(1.25)))
        < 1e-12
    )

    var b32 = (rng.standard_normal(_sh3(2, 4, 4))).astype(F32)
    var bsym = b32 + mj.linalg.matrix_transpose(b32)
    var r32 = eigh(bsym)
    assert_equal(r32.eigenvalues.dtype().name(), "float32")
    assert_equal(r32.eigenvectors.dtype().name(), "float32")
    assert_equal(r32.eigenvalues.shape(0), 2)
    assert_equal(r32.eigenvalues.shape(1), 4)

    var e0 = empty([0, 0], F64)
    var re0 = eigh(e0)
    assert_equal(re0.eigenvalues.shape(0), 0)
    assert_equal(re0.eigenvectors.shape(0), 0)


def test_eig_and_eigvals_general() raises:
    """Verify ``eig`` and ``eigvals`` on real, complex, rotation, cyclic, and random matrices.
    """
    var rng = default_rng(1202)

    # 1. Real 2x2 rotation [[0, -1], [1, 0]] -> eigenvalues +/- i
    var rot = _arr_f64([0.0, -1.0, 1.0, 0.0]).reshape([2, 2])
    var r_rot = eig(rot)
    assert_equal(r_rot.eigenvalues.dtype().name(), "complex128")
    assert_equal(r_rot.eigenvectors.dtype().name(), "complex128")
    var av_rot = matmul(rot.astype(C128), r_rot.eigenvectors)
    var vd_rot = matmul(
        r_rot.eigenvectors, _diag_mat(r_rot.eigenvalues, DTypeCode.COMPLEX128)
    )
    assert_true(_frob(av_rot - vd_rot) < 1e-12)

    # 2. Cyclic permutation matrix (N=8, tests exceptional shift breaking symmetry!)
    var cyc = empty([8, 8], F64)
    for i in range(64):
        cyc.data_ptr().unsafe_offset(cyc.offset()).unsafe_bitcast[
            Float64
        ]().unsafe_store(i, 0.0)
    for i in range(8):
        var j = (i + 1) % 8
        cyc.data_ptr().unsafe_offset(cyc.offset()).unsafe_bitcast[
            Float64
        ]().unsafe_store(i * 8 + j, 1.0)
    _ = cyc.size()
    var r_cyc = eig(cyc)
    var av_cyc = matmul(cyc.astype(C128), r_cyc.eigenvectors)
    var vd_cyc = matmul(
        r_cyc.eigenvectors, _diag_mat(r_cyc.eigenvalues, DTypeCode.COMPLEX128)
    )
    assert_true(_frob(av_cyc - vd_cyc) < 1e-11)
    # Every eigenvalue lies on unit circle |lambda_i| == 1
    var wp = (
        r_cyc.eigenvalues.data_ptr()
        .unsafe_offset(r_cyc.eigenvalues.offset())
        .unsafe_bitcast[Float64]()
    )
    for i in range(8):
        var mag = sqrt(
            wp.unsafe_load(2 * i) * wp.unsafe_load(2 * i)
            + wp.unsafe_load(2 * i + 1) * wp.unsafe_load(2 * i + 1)
        )
        assert_true(abs(mag - 1.0) < 1e-12)
    _ = r_cyc.eigenvalues.size()

    # 3. Random general real matrices (N = 4, 16, 48)
    for n in [4, 16, 48]:
        var a = rng.standard_normal(_sh2(n, n))
        var na = _frob(a) + 1.0
        var res = eig(a)
        var av = matmul(a.astype(C128), res.eigenvectors)
        var vd = matmul(
            res.eigenvectors, _diag_mat(res.eigenvalues, DTypeCode.COMPLEX128)
        )
        var rel = _frob(av - vd) / na
        assert_true(
            rel < 1e-11, String("eig real residual failed n=", n, " err=", rel)
        )
        # Trace == sum(eigenvalues)
        var tr_a = trace(a).item_as[DType.float64]()
        var sum_re: Float64 = 0.0
        var sum_im: Float64 = 0.0
        var ep = (
            res.eigenvalues.data_ptr()
            .unsafe_offset(res.eigenvalues.offset())
            .unsafe_bitcast[Float64]()
        )
        for i in range(n):
            sum_re += ep.unsafe_load(2 * i)
            sum_im += ep.unsafe_load(2 * i + 1)
        _ = res.eigenvalues.size()
        assert_true(abs(sum_re - tr_a) < 1e-10 * na)
        assert_true(abs(sum_im) < 1e-10 * na)
        # Unit column norms
        var col_nrms = norm(res.eigenvectors, axis=0)
        for j in range(n):
            assert_true(abs(col_nrms.item_as[DType.float64](j) - 1.0) < 1e-11)
        # eigvals parity
        var w_only = eigvals(a)
        assert_equal(w_only.dtype().name(), "complex128")
        assert_true(_frob(w_only - res.eigenvalues) / na < 1e-11)

    # 4. Random general complex matrices (N = 4, 16, 32)
    for n in [4, 16, 32]:
        var a = _make_cplx(
            rng.standard_normal(_sh2(n, n)), rng.standard_normal(_sh2(n, n))
        )
        var na = _frob(a) + 1.0
        var res = eig(a)
        var av = matmul(a, res.eigenvectors)
        var vd = matmul(
            res.eigenvectors, _diag_mat(res.eigenvalues, DTypeCode.COMPLEX128)
        )
        var rel = _frob(av - vd) / na
        assert_true(
            rel < 1e-11, String("eig cplx residual failed n=", n, " err=", rel)
        )
        var w_only = eigvals(a)
        assert_true(_frob(w_only - res.eigenvalues) / na < 1e-11)

    # 5. float32 -> complex64, int32 -> complex128, batched (2, 4, 4), empty 0x0
    var a32 = rng.standard_normal(_sh2(5, 5)).astype(F32)
    var r32 = eig(a32)
    assert_equal(r32.eigenvalues.dtype().name(), "complex64")
    assert_equal(r32.eigenvectors.dtype().name(), "complex64")
    var w_i32 = eigvals(mj.eye(3).astype(I32))
    assert_equal(w_i32.dtype().name(), "complex128")
    var b3 = rng.standard_normal(_sh3(2, 4, 4))
    var rb3 = eig(b3)
    assert_equal(rb3.eigenvalues.shape(0), 2)
    assert_equal(rb3.eigenvalues.shape(1), 4)
    assert_equal(rb3.eigenvectors.shape(2), 4)
    var re0 = eig(empty([0, 0], F64))
    assert_equal(re0.eigenvalues.shape(0), 0)
    assert_equal(re0.eigenvalues.dtype().name(), "complex128")


def _check_svd_pair(
    a: NDArray, full_matrices: Bool, hermitian: Bool = False
) raises:
    """Assert SVD reconstruction, unitarity, descending S, and svdvals parity.
    """
    var m = a.shape(0)
    var n = a.shape(1)
    var k = m if m < n else n
    var mu = m if full_matrices else k
    var nvh = n if full_matrices else k
    var is_cplx = (
        a.dtype().code == DTypeCode.COMPLEX128
        or a.dtype().code == DTypeCode.COMPLEX64
    )
    var sv = svd(a, full_matrices=full_matrices, hermitian=hermitian)
    assert_equal(sv.U.shape(0), m)
    assert_equal(sv.U.shape(1), mu)
    assert_equal(sv.S.shape(0), k)
    assert_equal(sv.Vh.shape(0), nvh)
    assert_equal(sv.Vh.shape(1), n)

    var s64 = sv.S.astype(F64)
    for i in range(k):
        assert_true(s64.item_as[DType.float64](i) >= 0.0)
        if i + 1 < k:
            assert_true(
                s64.item_as[DType.float64](i)
                >= s64.item_as[DType.float64](i + 1) - 1e-12
            )

    var work_code = DTypeCode.COMPLEX128 if is_cplx else DTypeCode.FLOAT64
    var u_w = sv.U.astype(DTypeDesc(work_code))
    var vh_w = sv.Vh.astype(DTypeDesc(work_code))
    var a_w = a.astype(DTypeDesc(work_code))
    var na = _frob(a_w) + 1.0

    # Build mu x nvh sigma matrix
    var sig = empty([mu, nvh], DTypeDesc(work_code))
    var nbytes = sig.size() * Int(sig.dtype().itemsize)
    for b in range(nbytes):
        sig.data_ptr().unsafe_offset(sig.offset() + b).unsafe_store(0, UInt8(0))
    if not is_cplx:
        var sp = (
            sig.data_ptr().unsafe_offset(sig.offset()).unsafe_bitcast[Float64]()
        )
        for i in range(k):
            sp.unsafe_store(i * nvh + i, s64.item_as[DType.float64](i))
    else:
        var sp = (
            sig.data_ptr().unsafe_offset(sig.offset()).unsafe_bitcast[Float64]()
        )
        for i in range(k):
            sp.unsafe_store(2 * (i * nvh + i), s64.item_as[DType.float64](i))
    _ = sig.size()

    var rec = matmul(matmul(u_w, sig), vh_w)
    var tol = 1e-4 if (
        a.dtype().code == DTypeCode.FLOAT32
        or a.dtype().code == DTypeCode.COMPLEX64
    ) else 1e-11
    var err_rec = _frob(rec - a_w) / na
    assert_true(
        err_rec < tol,
        String(
            "SVD recon failed ",
            m,
            "x",
            n,
            " fm=",
            full_matrices,
            " err=",
            err_rec,
        ),
    )
    var eye_u = mj.eye(mu).astype(DTypeDesc(work_code))
    var eye_v = mj.eye(nvh).astype(DTypeDesc(work_code))
    var err_u = _frob(matmul(_conj_t(u_w), u_w) - eye_u)
    var err_v = _frob(matmul(vh_w, _conj_t(vh_w)) - eye_v)
    assert_true(
        err_u < tol, String("SVD U orth failed ", m, "x", n, " err=", err_u)
    )
    assert_true(
        err_v < tol, String("SVD V orth failed ", m, "x", n, " err=", err_v)
    )

    var sv_only = svdvals(a, hermitian=hermitian)
    var s_diff = _frob(sv_only.astype(F64) - s64) / na
    assert_true(
        s_diff < tol, String("svdvals mismatch ", m, "x", n, " err=", s_diff)
    )


def test_svd_and_svdvals() raises:
    """Verify ``svd`` and ``svdvals`` across DBDSQR, DBDSDC, Chan R-SVD, wide, complex, rank-def, empty.
    """
    var rng = default_rng(1303)

    # Real square across DBDSDC cutoff (32 <-> 33) and up to 96
    for n in [1, 2, 5, 32, 33, 65, 96]:
        var a = rng.standard_normal(_sh2(n, n))
        _check_svd_pair(a, True)
        _check_svd_pair(a, False)

    # Tall (triggers Chan R-SVD M >= 1.6 N) & Wide
    _check_svd_pair(rng.standard_normal(_sh2(12, 4)), True)
    _check_svd_pair(rng.standard_normal(_sh2(12, 4)), False)
    _check_svd_pair(rng.standard_normal(_sh2(100, 35)), False)
    _check_svd_pair(rng.standard_normal(_sh2(4, 12)), True)
    _check_svd_pair(rng.standard_normal(_sh2(4, 12)), False)
    _check_svd_pair(rng.standard_normal(_sh2(20, 60)), False)

    # Rank-deficient (50x50 of rank 10 -> tests DBDSDC zero-singular-value deflation!)
    var l_fac = rng.standard_normal(_sh2(50, 10))
    var r_fac = rng.standard_normal(_sh2(10, 50))
    var rk10 = matmul(l_fac, r_fac)
    _check_svd_pair(rk10, True)

    # Zero matrix (40x40)
    _check_svd_pair(zeros([40, 40], F64), True)

    # Complex square (>32), tall (Chan R-SVD), wide
    var c_sq = _make_cplx(
        rng.standard_normal(_sh2(36, 36)), rng.standard_normal(_sh2(36, 36))
    )
    _check_svd_pair(c_sq, True)
    var c_tall = _make_cplx(
        rng.standard_normal(_sh2(64, 20)), rng.standard_normal(_sh2(64, 20))
    )
    _check_svd_pair(c_tall, False)
    var c_wide = _make_cplx(
        rng.standard_normal(_sh2(10, 28)), rng.standard_normal(_sh2(10, 28))
    )
    _check_svd_pair(c_wide, True)

    # Hermitian fast path (real & complex)
    var g = rng.standard_normal(_sh2(18, 18))
    _check_svd_pair(g + g.transpose([1, 0]), True, True)
    var cg = _make_cplx(
        rng.standard_normal(_sh2(18, 18)), rng.standard_normal(_sh2(18, 18))
    )
    _check_svd_pair(cg + _conj_t(cg), True, True)

    # float32 & complex64
    _check_svd_pair(rng.standard_normal(_sh2(10, 8)).astype(F32), False)
    _check_svd_pair(
        _make_cplx(
            rng.standard_normal(_sh2(8, 10)), rng.standard_normal(_sh2(8, 10))
        ).astype(C64),
        False,
    )

    # Empty shapes (0,0), (3,0), (0,3)
    var sv30_t = svd(empty([3, 0], F64), full_matrices=True)
    assert_equal(sv30_t.U.shape(0), 3)
    assert_equal(sv30_t.U.shape(1), 3)
    assert_equal(sv30_t.S.shape(0), 0)
    assert_equal(sv30_t.Vh.shape(0), 0)
    assert_true(_frob(sv30_t.U - mj.eye(3)) < 1e-15)
    var sv03_t = svd(empty([0, 3], F64), full_matrices=True)
    assert_equal(sv03_t.Vh.shape(0), 3)
    assert_equal(sv03_t.Vh.shape(1), 3)
    assert_true(_frob(sv03_t.Vh - mj.eye(3)) < 1e-15)


def test_pinv_lstsq_matrix_rank_cond() raises:
    """Verify ``pinv``, ``lstsq``, ``matrix_rank``, and ``cond`` across edge cases.
    """
    var rng = default_rng(1404)

    # 1. pinv: Moore-Penrose 4 axioms on tall, wide, rank-deficient, complex
    var a_rd = matmul(
        rng.standard_normal(_sh2(10, 4)), rng.standard_normal(_sh2(4, 7))
    )
    var ap = pinv(a_rd)
    assert_equal(ap.shape(0), 7)
    assert_equal(ap.shape(1), 10)
    assert_true(
        _frob(matmul(matmul(a_rd, ap), a_rd) - a_rd) / _frob(a_rd) < 1e-11
    )
    assert_true(_frob(matmul(matmul(ap, a_rd), ap) - ap) / _frob(ap) < 1e-11)
    var aap = matmul(a_rd, ap)
    var apa = matmul(ap, a_rd)
    assert_true(_frob(aap - aap.transpose([1, 0])) < 1e-11)
    assert_true(_frob(apa - apa.transpose([1, 0])) < 1e-11)

    # pinv float32 rtol_auto vs default rcond=1e-15
    var d32 = _diag_mat(_arr_f64([1.0, 1e-8]), DTypeCode.FLOAT64).astype(F32)
    var p_auto = pinv(d32, rtol_auto=True)
    assert_true(abs(Float64(p_auto.item_as[DType.float32](1, 1))) == 0.0)
    var p_def = pinv(d32)
    assert_true(
        abs(Float64(p_def.item_as[DType.float32](1, 1)) - 1e8) / 1e8 < 1e-4
    )

    # pinv empty preserves int32 and float16
    var pe_i32 = pinv(empty([0, 3], I32))
    assert_equal(pe_i32.dtype().name(), "int32")
    assert_equal(pe_i32.shape(0), 3)
    assert_equal(pe_i32.shape(1), 0)
    var pe_f16 = pinv(empty([2, 0], F16))
    assert_equal(pe_f16.dtype().name(), "float16")

    # pinv broadcast rcond array
    var d_stack = empty([2, 2, 2], F64)
    for b in range(2):
        var base = b * 4
        var p = (
            d_stack.data_ptr()
            .unsafe_offset(d_stack.offset())
            .unsafe_bitcast[Float64]()
        )
        p.unsafe_store(base + 0, 1.0)
        p.unsafe_store(base + 1, 0.0)
        p.unsafe_store(base + 2, 0.0)
        p.unsafe_store(base + 3, 1e-3)
    _ = d_stack.size()
    var p_bc = pinv(d_stack, _arr_f64([1e-2, 1e-4]))
    assert_true(abs(p_bc.item_as[DType.float64](0, 1, 1)) == 0.0)
    assert_true(abs(p_bc.item_as[DType.float64](1, 1, 1) - 1000.0) < 1e-8)

    # 2. lstsq: overdetermined 1D & 2D, underdetermined, complex, empty (3,0)
    var a_ov = rng.standard_normal(_sh2(20, 5))
    var b_ov = rng.standard_normal(_sh1(20))
    var l_ov = lstsq(a_ov, b_ov)
    assert_equal(l_ov.x.ndim(), 1)
    assert_equal(l_ov.x.shape(0), 5)
    assert_equal(l_ov.rank, 5)
    assert_equal(l_ov.residuals.shape(0), 1)
    # Normal equation optimality: A^T (A x - b) == 0
    var resid_vec = matmul(a_ov, l_ov.x) - b_ov
    assert_true(
        norm(matmul(a_ov.transpose([1, 0]), resid_vec)).item_as[DType.float64]()
        < 1e-11
    )
    var exact_ssq = norm(resid_vec).item_as[DType.float64]()
    assert_true(
        abs(l_ov.residuals.item_as[DType.float64](0) - exact_ssq * exact_ssq)
        < 1e-11
    )

    var a_un = rng.standard_normal(_sh2(4, 9))
    var b_un = rng.standard_normal(_sh2(4, 2))
    var l_un = lstsq(a_un, b_un)
    assert_equal(l_un.x.shape(0), 9)
    assert_equal(l_un.x.shape(1), 2)
    assert_equal(l_un.residuals.shape(0), 0)
    assert_equal(l_un.rank, 4)
    assert_true(_frob(matmul(a_un, l_un.x) - b_un) < 1e-11)

    # Empty (3, 0), (3,) -> residuals = [sum(b^2)]
    var l_e30 = lstsq(empty([3, 0], F64), _arr_f64([2.0, 3.0, 4.0]))
    assert_equal(l_e30.x.shape(0), 0)
    assert_equal(l_e30.rank, 0)
    assert_equal(l_e30.residuals.shape(0), 1)
    assert_true(abs(l_e30.residuals.item_as[DType.float64](0) - 29.0) < 1e-12)

    # 3. matrix_rank: 0D, 1D (incl. f16), 2D rank-def, broadcast rtol/tol
    assert_equal(
        matrix_rank(_arr_f64([0.0]).reshape([])).item_as[DType.int64](), 0
    )
    assert_equal(
        matrix_rank(_arr_f64([5.0]).reshape([])).item_as[DType.int64](), 1
    )
    assert_equal(
        matrix_rank(_arr_f64([0.0, 1.0]).astype(F16)).item_as[DType.int64](), 1
    )
    assert_equal(matrix_rank(a_rd).item_as[DType.int64](), 4)
    assert_equal(matrix_rank(d32).item_as[DType.int64](), 1)
    var rk_bc = matrix_rank(d_stack, rtol=_arr_f64([1e-2, 1e-4]))
    assert_equal(rk_bc.item_as[DType.int64](0), 1)
    assert_equal(rk_bc.item_as[DType.int64](1), 2)

    # 4. cond: all 9 norms, singular -> inf, NaN -> nan, non-square p=2/-2
    var diag_m = _diag_mat(_arr_f64([2.0, 6.0]), DTypeCode.FLOAT64)
    var inf_v = Float64(1.0) / Float64(0.0)
    assert_true(abs(cond(diag_m).item_as[DType.float64]() - 3.0) < 1e-12)
    assert_true(abs(cond(diag_m, 2).item_as[DType.float64]() - 3.0) < 1e-12)
    assert_true(
        abs(cond(diag_m, -2).item_as[DType.float64]() - (1.0 / 3.0)) < 1e-12
    )
    assert_true(abs(cond(diag_m, 1).item_as[DType.float64]() - 3.0) < 1e-12)
    assert_true(
        abs(cond(diag_m, -1).item_as[DType.float64]() - (1.0 / 3.0)) < 1e-12
    )
    assert_true(abs(cond(diag_m, inf_v).item_as[DType.float64]() - 3.0) < 1e-12)
    assert_true(
        abs(cond(diag_m, -inf_v).item_as[DType.float64]() - (1.0 / 3.0)) < 1e-12
    )
    assert_true(
        abs(
            cond(diag_m, "fro").item_as[DType.float64]()
            - sqrt(40.0) * sqrt(1.0 / 4.0 + 1.0 / 36.0)
        )
        < 1e-12
    )
    assert_true(
        abs(
            cond(diag_m, "nuc").item_as[DType.float64]()
            - 8.0 * (0.5 + 1.0 / 6.0)
        )
        < 1e-12
    )

    var z2 = zeros([2, 2], F64)
    assert_true(cond(z2).item_as[DType.float64]() == inf_v)
    assert_true(cond(z2, -2).item_as[DType.float64]() == inf_v)
    assert_true(cond(z2, 1).item_as[DType.float64]() == inf_v)
    assert_true(cond(z2, "nuc").item_as[DType.float64]() == inf_v)

    var nan_v = Float64(0.0) / Float64(0.0)
    var nan_m = _arr_f64([1.0, nan_v, 0.0, 1.0]).reshape([2, 2])
    var cn2 = cond(nan_m).item_as[DType.float64]()
    assert_true(cn2 != cn2)
    var cn1 = cond(nan_m, 1).item_as[DType.float64]()
    assert_true(cn1 != cn1)
    var cnn = cond(nan_m, "nuc").item_as[DType.float64]()
    assert_true(cnn != cnn)

    # Empty batch (0, 2, 2) -> empty (0,)
    var c_eb = cond(empty([0, 2, 2], F64))
    assert_equal(c_eb.ndim(), 1)
    assert_equal(c_eb.shape(0), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
