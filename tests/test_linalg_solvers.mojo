"""LA-1 solver & direct factorization unit suite for ``mojito.linalg``.

Tests ``solve``, ``inv``, ``det``, ``slogdet``, ``cholesky``, ``qr``, ``qr_r``,
``qr_raw``, ``matrix_power``, ``multi_dot``, ``tensorsolve``, and ``tensorinv``
across real/complex dtypes, block boundaries (N in {0, 1, 2, 4, 17, 63, 64, 65,
97}), batched N-D stacks, non-contiguous views, and edge cases.
"""

from std.collections import List
from std.math import abs, log
from std.testing import TestSuite, assert_equal, assert_true

import mojito as mj
from mojito.array import NDArray, empty, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.linalg import (
    cholesky,
    det,
    inv,
    matmul,
    matrix_power,
    multi_dot,
    qr,
    qr_r,
    qr_raw,
    slogdet,
    solve,
    tensorinv,
    tensorsolve,
)
from mojito.random import default_rng


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F32 = DTypeDesc(DTypeCode.FLOAT32)
comptime C128 = DTypeDesc(DTypeCode.COMPLEX128)
comptime C64 = DTypeDesc(DTypeCode.COMPLEX64)


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var out = empty([len(vals)], F64)
    var p = out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = out.size()
    return out^


def _arr_i64(imm vals: List[Int64]) raises -> NDArray:
    var out = empty([len(vals)], DTypeDesc(DTypeCode.INT64))
    var p = out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Int64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = out.size()
    return out^


def _sh2(a: Int, b: Int) -> List[Int]:
    return [a, b]


def _sh3(a: Int, b: Int, c: Int) -> List[Int]:
    return [a, b, c]


def _sh4(a: Int, b: Int, c: Int, d: Int) -> List[Int]:
    return [a, b, c, d]


def _max_diff_f64(a: NDArray, b: NDArray) raises -> Float64:
    """Return max absolute element difference between two arrays."""
    var ac = a.astype(F64).copy()
    var bc = b.astype(F64).copy()
    assert_equal(ac.size(), bc.size(), "size mismatch")
    var mx: Float64 = 0.0
    var ap = ac.data_ptr().unsafe_offset(ac.offset()).unsafe_bitcast[Float64]()
    var bp = bc.data_ptr().unsafe_offset(bc.offset()).unsafe_bitcast[Float64]()
    for i in range(ac.size()):
        var d = abs(ap.unsafe_load(i) - bp.unsafe_load(i))
        if d > mx:
            mx = d
    _ = ac.size()
    _ = bc.size()
    return mx


def _max_diff_c128(a: NDArray, b: NDArray) raises -> Float64:
    """Return max complex component diff between two complex128 arrays."""
    var ac = a.astype(C128).copy()
    var bc = b.astype(C128).copy()
    assert_equal(ac.size(), bc.size(), "complex size mismatch")
    var mx: Float64 = 0.0
    var ap = ac.data_ptr().unsafe_offset(ac.offset()).unsafe_bitcast[Float64]()
    var bp = bc.data_ptr().unsafe_offset(bc.offset()).unsafe_bitcast[Float64]()
    for i in range(2 * ac.size()):
        var d = abs(ap.unsafe_load(i) - bp.unsafe_load(i))
        if d > mx:
            mx = d
    _ = ac.size()
    _ = bc.size()
    return mx


def _make_complex_mat(
    rng: mj.random.Generator, m: Int, n: Int, diag_shift: Float64
) raises -> NDArray:
    """Build a well-conditioned ``m x n`` complex128 matrix."""
    var re = rng.standard_normal(_sh2(m, n))
    var im = rng.standard_normal(_sh2(m, n))
    var out = empty(_sh2(m, n), C128)
    var rp = re.data_ptr().unsafe_offset(re.offset()).unsafe_bitcast[Float64]()
    var ip = im.data_ptr().unsafe_offset(im.offset()).unsafe_bitcast[Float64]()
    var op = (
        out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    )
    for i in range(m):
        for j in range(n):
            var k = i * n + j
            var rv = rp.unsafe_load(k)
            if i == j:
                rv += diag_shift
            op.unsafe_store(2 * k, rv)
            op.unsafe_store(2 * k + 1, ip.unsafe_load(k))
    _ = re.size()
    _ = im.size()
    _ = out.size()
    return out^


def _conj_transpose(a: NDArray) raises -> NDArray:
    """Return conjugate transpose ``a.conj().T`` for 2-D complex or real ``a``.
    """
    var t = a.transpose().copy()
    if t.dtype().code == DTypeCode.COMPLEX128:
        var p = t.data_ptr().unsafe_offset(t.offset()).unsafe_bitcast[Float64]()
        for i in range(t.size()):
            p.unsafe_store(2 * i + 1, -p.unsafe_load(2 * i + 1))
    elif t.dtype().code == DTypeCode.COMPLEX64:
        var p = t.data_ptr().unsafe_offset(t.offset()).unsafe_bitcast[Float32]()
        for i in range(t.size()):
            p.unsafe_store(2 * i + 1, -p.unsafe_load(2 * i + 1))
    _ = t.size()
    return t^


def test_solve_and_inv_real_and_complex() raises:
    """Verify blocked LU ``solve`` and ``inv`` across block boundaries and dtypes.
    """
    var rng = default_rng(101)
    for n in [1, 2, 4, 17, 63, 64, 65, 97]:
        var a = rng.standard_normal(_sh2(n, n)) + mj.eye(n) * Float64(n)
        var b1 = rng.standard_normal(n)
        var x1 = solve(a, b1)
        assert_equal(x1.ndim(), 1, "solve 1d ndim")
        assert_equal(x1.shape(0), n, "solve 1d shape")
        var r1 = _max_diff_f64(matmul(a, x1), b1)
        assert_true(r1 < 1e-11, String("solve 1d residual n=", n, " r=", r1))

        var b2 = rng.standard_normal(_sh2(n, 5))
        var x2 = solve(a, b2)
        assert_equal(x2.ndim(), 2, "solve 2d ndim")
        assert_equal(x2.shape(0), n, "solve 2d rows")
        assert_equal(x2.shape(1), 5, "solve 2d cols")
        var r2 = _max_diff_f64(matmul(a, x2), b2)
        assert_true(r2 < 1e-11, String("solve 2d residual n=", n, " r=", r2))

        var a32 = a.astype(F32)
        var b32 = b1.astype(F32)
        var x32 = solve(a32, b32)
        assert_equal(x32.dtype().name(), "float32", "solve f32 dtype")
        var r32 = _max_diff_f64(matmul(a32, x32), b32)
        assert_true(r32 < 1e-4, String("solve f32 residual n=", n, " r=", r32))

        var ainv = inv(a)
        var ri = _max_diff_f64(matmul(a, ainv), mj.eye(n))
        var ri_l = _max_diff_f64(matmul(ainv, a), mj.eye(n))
        assert_true(ri < 1e-11, String("inv right n=", n, " r=", ri))
        assert_true(ri_l < 1e-11, String("inv left n=", n, " r=", ri_l))

    for n in [2, 17, 70]:
        var ac = _make_complex_mat(rng, n, n, Float64(n))
        var bc = _make_complex_mat(rng, n, 3, 0.0)
        var xc = solve(ac, bc)
        var rc = _max_diff_c128(matmul(ac, xc), bc)
        assert_true(rc < 1e-11, String("complex solve n=", n, " r=", rc))
        var ac_inv = inv(ac)
        var eye_c = mj.eye(n).astype(C128)
        var rci = _max_diff_c128(matmul(ac, ac_inv), eye_c)
        assert_true(rci < 1e-11, String("complex inv n=", n, " r=", rci))

        var ac64 = ac.astype(C64)
        var bc64 = bc.astype(C64)
        var xc64 = solve(ac64, bc64)
        assert_equal(xc64.dtype().name(), "complex64", "c64 solve dtype")
        assert_true(_max_diff_c128(matmul(ac64, xc64), bc64) < 1e-4)

    var ab = rng.standard_normal(_sh3(3, 4, 4)) + mj.eye(4) * 5.0
    var bv = rng.standard_normal(4)
    var xb = solve(ab, bv)
    assert_equal(xb.ndim(), 2, "batched solve 1d b ndim")
    assert_equal(xb.shape(0), 3, "batched solve dim0")
    assert_equal(xb.shape(1), 4, "batched solve dim1")
    var ab_inv = inv(ab)
    var id3 = zeros(_sh3(3, 4, 4), F64) + mj.eye(4)
    assert_true(_max_diff_f64(matmul(ab, ab_inv), id3) < 1e-11)

    var e0 = zeros(_sh2(0, 0), F64)
    var e0_inv = inv(e0)
    assert_equal(e0_inv.shape(0), 0)
    assert_equal(e0_inv.shape(1), 0)


def test_det_and_slogdet() raises:
    """Verify ``det`` and ``slogdet`` including overflow resilience, singular, complex, and empty.
    """
    var e0 = zeros(_sh2(0, 0), F64)
    var d0 = det(e0)
    assert_equal(d0.ndim(), 0)
    assert_true(abs(d0.item_as[DType.float64]() - 1.0) < 1e-15)
    var sd0 = slogdet(e0)
    assert_true(abs(sd0.sign.item_as[DType.float64]() - 1.0) < 1e-15)
    assert_true(abs(sd0.logabsdet.item_as[DType.float64]()) < 1e-15)

    var svals: List[Float64] = [1.0, 2.0, 2.0, 4.0]
    var sing = _arr_f64(svals).reshape(_sh2(2, 2))
    assert_true(det(sing).item_as[DType.float64]() == 0.0)
    var sds = slogdet(sing)
    assert_true(sds.sign.item_as[DType.float64]() == 0.0)
    assert_true(sds.logabsdet.item_as[DType.float64]() < -1e300)

    var big = mj.eye(500) * 0.1
    var sd_big = slogdet(big)
    assert_true(abs(sd_big.sign.item_as[DType.float64]() - 1.0) < 1e-12)
    var want_log = 500.0 * log(0.1)
    assert_true(
        abs(sd_big.logabsdet.item_as[DType.float64]() - want_log) < 1e-10
    )

    var rng = default_rng(202)
    var a = rng.standard_normal(_sh2(12, 12)) + mj.eye(12) * 3.0
    var b = rng.standard_normal(_sh2(12, 12)) + mj.eye(12) * 3.0
    var sda = slogdet(a)
    var sdb = slogdet(b)
    var sdab = slogdet(matmul(a, b))
    var prod_s = (
        sda.sign.item_as[DType.float64]() * sdb.sign.item_as[DType.float64]()
    )
    var sum_l = (
        sda.logabsdet.item_as[DType.float64]()
        + sdb.logabsdet.item_as[DType.float64]()
    )
    assert_true(abs(sdab.sign.item_as[DType.float64]() - prod_s) < 1e-12)
    assert_true(abs(sdab.logabsdet.item_as[DType.float64]() - sum_l) < 1e-11)

    var ac = _make_complex_mat(rng, 8, 8, 4.0)
    var bc = _make_complex_mat(rng, 8, 8, 4.0)
    var dc_a = det(ac)
    var dc_b = det(bc)
    var dc_ab = det(matmul(ac, bc))
    var prod_c = dc_a * dc_b
    var scale_c = mj.linalg.norm(prod_c).item_as[DType.float64]()
    assert_true(_max_diff_c128(dc_ab, prod_c) / scale_c < 1e-12)


def test_cholesky_lower_upper_real_complex() raises:
    """Verify blocked ``cholesky`` (lower & upper, real & complex, block boundaries).
    """
    var rng = default_rng(303)
    for n in [1, 2, 5, 64, 65, 96]:
        var g = rng.standard_normal(_sh2(n, n))
        var spd = matmul(g, g.transpose()) + mj.eye(n) * Float64(n)
        var L = cholesky(spd)
        var U = cholesky(spd, upper=True)
        assert_true(_max_diff_f64(matmul(L, L.transpose()), spd) < 1e-10)
        assert_true(_max_diff_f64(matmul(U.transpose(), U), spd) < 1e-10)
        assert_true(_max_diff_f64(L.transpose(), U) < 1e-10)

        var spd32 = spd.astype(F32)
        var L32 = cholesky(spd32)
        assert_equal(L32.dtype().name(), "float32")
        assert_true(_max_diff_f64(matmul(L32, L32.transpose()), spd32) < 1e-3)

    var gc = _make_complex_mat(rng, 70, 70, 0.0)
    var hpd = matmul(gc, _conj_transpose(gc)) + mj.eye(70).astype(C128) * 70.0
    var Lc = cholesky(hpd)
    var Uc = cholesky(hpd, upper=True)
    assert_true(_max_diff_c128(matmul(Lc, _conj_transpose(Lc)), hpd) < 1e-10)
    assert_true(_max_diff_c128(matmul(_conj_transpose(Uc), Uc), hpd) < 1e-10)


def test_qr_all_modes_real_complex() raises:
    """Verify blocked compact-WY ``qr``, ``qr_r``, and ``qr_raw`` across shapes.
    """
    var rng = default_rng(404)
    var ms: List[Int] = [1, 5, 9, 4, 70, 80, 65]
    var ns: List[Int] = [1, 5, 4, 9, 70, 65, 80]

    for idx in range(len(ms)):
        var m = ms[idx]
        var n = ns[idx]
        var k = m if m < n else n
        var a = rng.standard_normal(_sh2(m, n))

        var res = qr(a, mode="reduced")
        assert_equal(res.Q.shape(0), m)
        assert_equal(res.Q.shape(1), k)
        assert_equal(res.R.shape(0), k)
        assert_equal(res.R.shape(1), n)
        assert_true(_max_diff_f64(matmul(res.Q, res.R), a) < 1e-11)
        assert_true(
            _max_diff_f64(matmul(res.Q.transpose(), res.Q), mj.eye(k)) < 1e-11
        )

        var res_c = qr(a, mode="complete")
        assert_equal(res_c.Q.shape(0), m)
        assert_equal(res_c.Q.shape(1), m)
        assert_equal(res_c.R.shape(0), m)
        assert_equal(res_c.R.shape(1), n)
        assert_true(_max_diff_f64(matmul(res_c.Q, res_c.R), a) < 1e-11)
        assert_true(
            _max_diff_f64(matmul(res_c.Q.transpose(), res_c.Q), mj.eye(m))
            < 1e-11
        )

        var r_only = qr_r(a)
        assert_true(_max_diff_f64(r_only, res.R) < 1e-13)

        var raw = qr_raw(a)
        assert_equal(raw.h.shape(0), n)
        assert_equal(raw.h.shape(1), m)
        assert_equal(raw.tau.shape(0), k)

    var cms: List[Int] = [10, 6, 70]
    var cns: List[Int] = [6, 10, 68]
    for idx in range(len(cms)):
        var m = cms[idx]
        var n = cns[idx]
        var k = m if m < n else n
        var ac = _make_complex_mat(rng, m, n, 0.0)
        var qr_res = qr(ac)
        assert_true(_max_diff_c128(matmul(qr_res.Q, qr_res.R), ac) < 1e-11)
        assert_true(
            _max_diff_c128(
                matmul(_conj_transpose(qr_res.Q), qr_res.Q),
                mj.eye(k).astype(C128),
            )
            < 1e-11
        )

    var e30 = zeros(_sh2(3, 0), F64)
    var q30 = qr(e30, mode="complete")
    assert_equal(q30.Q.shape(0), 3)
    assert_equal(q30.Q.shape(1), 3)
    assert_equal(q30.R.shape(0), 3)
    assert_equal(q30.R.shape(1), 0)
    assert_true(_max_diff_f64(q30.Q, mj.eye(3)) < 1e-15)


def test_matrix_power_multi_dot_and_tensor_solvers() raises:
    """Verify ``matrix_power``, ``multi_dot``, ``tensorsolve``, and ``tensorinv``.
    """
    var rvals: List[Float64] = [0.0, 1.0, -1.0, 0.0]
    var rot = _arr_f64(rvals).reshape(_sh2(2, 2))
    assert_true(_max_diff_f64(matrix_power(rot, 0), mj.eye(2)) < 1e-15)
    assert_true(_max_diff_f64(matrix_power(rot, 4), mj.eye(2)) < 1e-15)
    assert_true(_max_diff_f64(matrix_power(rot, -1), rot.transpose()) < 1e-15)
    assert_true(_max_diff_f64(matrix_power(rot, -3), rot) < 1e-15)

    var ivals: List[Int64] = [1, 2, 0, 1]
    var ai = _arr_i64(ivals).reshape(_sh2(2, 2))
    var ai5 = matrix_power(ai, 5)
    assert_equal(ai5.dtype().name(), "int64")
    assert_equal(ai5.item_as[DType.int64](0, 1), 10)

    var rng = default_rng(505)
    var A = rng.standard_normal(_sh2(5, 12))
    var B = rng.standard_normal(_sh2(12, 3))
    var C = rng.standard_normal(_sh2(3, 8))
    var D = rng.standard_normal(_sh2(8, 4))
    var chain = List[NDArray]()
    chain.append(A)
    chain.append(B)
    chain.append(C)
    chain.append(D)
    var md = multi_dot(chain)
    var ref_md = matmul(matmul(matmul(A, B), C), D)
    assert_true(_max_diff_f64(md, ref_md) < 1e-11)

    var v1 = rng.standard_normal(5)
    var v2 = rng.standard_normal(4)
    var chain1d = List[NDArray]()
    chain1d.append(v1)
    chain1d.append(A)
    chain1d.append(B)
    chain1d.append(C)
    chain1d.append(D)
    chain1d.append(v2)
    var md_scalar = multi_dot(chain1d)
    assert_equal(md_scalar.ndim(), 0)
    var ref_s = matmul(matmul(v1, ref_md), v2)
    assert_true(_max_diff_f64(md_scalar, ref_s) < 1e-11)

    var ta = mj.eye(24).reshape(_sh4(4, 6, 8, 3))
    var ta_inv = tensorinv(ta, ind=2)
    assert_equal(ta_inv.ndim(), 4)
    assert_equal(ta_inv.shape(0), 8)
    assert_equal(ta_inv.shape(1), 3)
    assert_equal(ta_inv.shape(2), 4)
    assert_equal(ta_inv.shape(3), 6)
    var tb = rng.standard_normal(_sh2(4, 6))
    var tx = tensorsolve(ta, tb)
    assert_equal(tx.shape(0), 8)
    assert_equal(tx.shape(1), 3)
    assert_true(_max_diff_f64(mj.linalg.tensordot(ta, tx, axes=2), tb) < 1e-12)
    assert_true(
        _max_diff_f64(mj.linalg.tensordot(ta_inv, tb, axes=2), tx) < 1e-12
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
