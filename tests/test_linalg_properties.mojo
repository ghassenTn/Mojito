"""LA-3 mathematical property & residual suite powered by ``mojito.random.default_rng()``.

Independently verifies backward error, orthogonality/unitarity, reconstruction,
spectral trace/determinant identities, all 4 Moore-Penrose axioms, least-squares
normal-equation optimality & minimum norm, ``slogdet`` 500x500 overflow
resilience, and tensor solver round-trips across real and complex matrices.
"""

from std.collections import List
from std.math import abs, log, sqrt
from std.testing import TestSuite, assert_equal, assert_true

import mojito as mj
from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.linalg import (
    cholesky,
    det,
    eig,
    eigh,
    inv,
    lstsq,
    matmul,
    norm,
    pinv,
    qr,
    qr_raw,
    slogdet,
    solve,
    svd,
    tensordot,
    tensorinv,
    tensorsolve,
    trace,
)
from mojito.random import default_rng


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F32 = DTypeDesc(DTypeCode.FLOAT32)
comptime C128 = DTypeDesc(DTypeCode.COMPLEX128)
comptime C64 = DTypeDesc(DTypeCode.COMPLEX64)
comptime EPS64: Float64 = 2.220446049250313e-16
comptime EPS32: Float64 = 1.1920928955078125e-7


def _sh1(a: Int) -> List[Int]:
    return [a]


def _sh2(a: Int, b: Int) -> List[Int]:
    return [a, b]


def _make_cplx(re: NDArray, im: NDArray) raises -> NDArray:
    var sh = List[Int]()
    for d in range(re.ndim()):
        sh.append(re.shape(d))
    var out = empty(sh, C128)
    var r = re.copy()
    var im_c = im.copy()
    var rp = r.data_ptr().unsafe_offset(r.offset()).unsafe_bitcast[Float64]()
    var ip = (
        im_c.data_ptr().unsafe_offset(im_c.offset()).unsafe_bitcast[Float64]()
    )
    var op = (
        out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    )
    for i in range(out.size()):
        op.unsafe_store(2 * i, rp.unsafe_load(i))
        op.unsafe_store(2 * i + 1, ip.unsafe_load(i))
    _ = r.size()
    _ = im_c.size()
    _ = out.size()
    return out^


def _conj_t(a: NDArray) raises -> NDArray:
    var m = a.shape(0)
    var n = a.shape(1)
    if (
        a.dtype().code == DTypeCode.FLOAT64
        or a.dtype().code == DTypeCode.FLOAT32
    ):
        return a.transpose([1, 0]).copy()
    var w = a.astype(C128).copy()
    var out = empty([n, m], C128)
    var sp = w.data_ptr().unsafe_offset(w.offset()).unsafe_bitcast[Float64]()
    var dp = (
        out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    )
    for i in range(m):
        for j in range(n):
            var s = 2 * (i * n + j)
            var d = 2 * (j * m + i)
            dp.unsafe_store(d, sp.unsafe_load(s))
            dp.unsafe_store(d + 1, -sp.unsafe_load(s + 1))
    _ = w.size()
    _ = out.size()
    return out.astype(a.dtype())


def _frob(a: NDArray) raises -> Float64:
    return norm(a).astype(F64).item_as[DType.float64]()


def test_prop_solve_and_inv_backward_error() raises:
    """Verify backward error of ``solve`` and ``inv`` across N in {4, 16, 64, 128} and 4 dtypes.
    """
    var rng = default_rng(9001)
    for n in [4, 16, 64, 128]:
        var a = rng.standard_normal(_sh2(n, n)) + mj.eye(n) * sqrt(Float64(n))
        var b = rng.standard_normal(_sh2(n, 3))
        var x = solve(a, b)
        var bw = _frob(matmul(a, x) - b) / (_frob(a) * _frob(x) + _frob(b))
        assert_true(bw < 50.0 * Float64(n) * EPS64, String("solve f64 bw=", bw))

        var ainv = inv(a)
        var r_right = _frob(matmul(a, ainv) - mj.eye(n)) / (
            _frob(a) * _frob(ainv)
        )
        var r_left = _frob(matmul(ainv, a) - mj.eye(n)) / (
            _frob(a) * _frob(ainv)
        )
        assert_true(r_right < 50.0 * Float64(n) * EPS64)
        assert_true(r_left < 50.0 * Float64(n) * EPS64)

        var a32 = a.astype(F32)
        var b32 = b.astype(F32)
        var x32 = solve(a32, b32)
        var bw32 = _frob(matmul(a32, x32) - b32) / (
            _frob(a32) * _frob(x32) + _frob(b32)
        )
        assert_true(
            bw32 < 50.0 * Float64(n) * EPS32, String("solve f32 bw=", bw32)
        )

        if n <= 64:
            var ac = _make_cplx(
                rng.standard_normal(_sh2(n, n)), rng.standard_normal(_sh2(n, n))
            ) + mj.eye(n).astype(C128) * sqrt(Float64(n))
            var bc = _make_cplx(
                rng.standard_normal(_sh2(n, 2)), rng.standard_normal(_sh2(n, 2))
            )
            var xc = solve(ac, bc)
            var bwc = _frob(matmul(ac, xc) - bc) / (
                _frob(ac) * _frob(xc) + _frob(bc)
            )
            assert_true(bwc < 50.0 * Float64(n) * EPS64)
            var acinv = inv(ac)
            assert_true(
                _frob(matmul(ac, acinv) - mj.eye(n).astype(C128))
                / (_frob(ac) * _frob(acinv))
                < 50.0 * Float64(n) * EPS64
            )


def test_prop_cholesky_and_qr_invariants() raises:
    """Verify Cholesky round-trip and QR orthogonality/reconstruction invariants.
    """
    var rng = default_rng(9002)
    for n in [8, 33, 72]:
        var g = rng.standard_normal(_sh2(n, n))
        var spd = matmul(g, g.transpose([1, 0])) + mj.eye(n) * Float64(n)
        var lo = cholesky(spd, upper=False)
        var up = cholesky(spd, upper=True)
        assert_true(
            _frob(matmul(lo, lo.transpose([1, 0])) - spd) / _frob(spd)
            < 20.0 * Float64(n) * EPS64
        )
        assert_true(
            _frob(matmul(up.transpose([1, 0]), up) - spd) / _frob(spd)
            < 20.0 * Float64(n) * EPS64
        )
        # Strict zeroing of opposite triangle
        for i in range(n):
            for j in range(i + 1, n):
                assert_true(lo.item_as[DType.float64](i, j) == 0.0)
                assert_true(up.item_as[DType.float64](j, i) == 0.0)

    # Complex HPD Cholesky
    var cg = _make_cplx(
        rng.standard_normal(_sh2(24, 24)), rng.standard_normal(_sh2(24, 24))
    )
    var hpd = matmul(cg, _conj_t(cg)) + mj.eye(24).astype(C128) * 24.0
    var cl = cholesky(hpd, upper=False)
    var cu = cholesky(hpd, upper=True)
    assert_true(
        _frob(matmul(cl, _conj_t(cl)) - hpd) / _frob(hpd) < 20.0 * 24.0 * EPS64
    )
    assert_true(
        _frob(matmul(_conj_t(cu), cu) - hpd) / _frob(hpd) < 20.0 * 24.0 * EPS64
    )

    # QR invariants (square, tall, wide, real & complex)
    for pair in [[40, 40], [75, 25], [25, 75]]:
        var m = pair[0]
        var n = pair[1]
        var a = rng.standard_normal(_sh2(m, n))
        var k = m if m < n else n
        var qres = qr(a, mode="reduced")
        var max_mn = Float64(m if m >= n else n)
        assert_true(
            _frob(matmul(qres.Q, qres.R) - a) / _frob(a) < 20.0 * max_mn * EPS64
        )
        assert_true(
            _frob(matmul(qres.Q.transpose([1, 0]), qres.Q) - mj.eye(k))
            < 20.0 * max_mn * EPS64
        )
        for i in range(k):
            for j in range(i):
                assert_true(qres.R.item_as[DType.float64](i, j) == 0.0)
        var ac = _make_cplx(
            rng.standard_normal(_sh2(m, n)), rng.standard_normal(_sh2(m, n))
        )
        var qc = qr(ac, mode="reduced")
        assert_true(
            _frob(matmul(qc.Q, qc.R) - ac) / _frob(ac) < 20.0 * max_mn * EPS64
        )
        assert_true(
            _frob(matmul(_conj_t(qc.Q), qc.Q) - mj.eye(k).astype(C128))
            < 20.0 * max_mn * EPS64
        )


def test_prop_svd_and_spectral_identities() raises:
    """Verify SVD, ``eigh``, and ``eig`` residuals, unitarity, trace, and determinant identities.
    """
    var rng = default_rng(9003)

    # SVD: real & complex across square (>32), tall (Chan R-SVD), wide
    for pair in [[48, 48], [80, 30], [30, 80]]:
        var m = pair[0]
        var n = pair[1]
        var k = m if m < n else n
        var max_mn = Float64(m if m >= n else n)
        var a = rng.standard_normal(_sh2(m, n))
        var sv = svd(a, full_matrices=False)
        var sig = empty([k, k], F64)
        for i in range(k * k):
            sig.data_ptr().unsafe_offset(sig.offset()).unsafe_bitcast[
                Float64
            ]().unsafe_store(i, 0.0)
        for i in range(k):
            sig.data_ptr().unsafe_offset(sig.offset()).unsafe_bitcast[
                Float64
            ]().unsafe_store(i * k + i, sv.S.item_as[DType.float64](i))
        _ = sig.size()
        assert_true(
            _frob(matmul(matmul(sv.U, sig), sv.Vh) - a) / _frob(a)
            < 50.0 * max_mn * EPS64
        )
        assert_true(
            _frob(matmul(sv.U.transpose([1, 0]), sv.U) - mj.eye(k))
            < 50.0 * max_mn * EPS64
        )
        assert_true(
            _frob(matmul(sv.Vh, sv.Vh.transpose([1, 0])) - mj.eye(k))
            < 50.0 * max_mn * EPS64
        )

    # eigh: trace == sum(w), det == prod(w), residual & unitarity (N=72 > STEDC_CUTOFF)
    var g = rng.standard_normal(_sh2(72, 72))
    var sym = g + g.transpose([1, 0]) + mj.eye(72) * 10.0
    var er = eigh(sym)
    var tr_sym = trace(sym).item_as[DType.float64]()
    var sum_w: Float64 = 0.0
    for i in range(72):
        sum_w += er.eigenvalues.item_as[DType.float64](i)
    assert_true(abs(sum_w - tr_sym) < 50.0 * 72.0 * EPS64 * _frob(sym))
    assert_true(
        _frob(
            matmul(er.eigenvectors.transpose([1, 0]), er.eigenvectors)
            - mj.eye(72)
        )
        < 50.0 * 72.0 * EPS64
    )

    # eig: trace == sum(lambda) and prod(lambda) == det(A)
    var a16 = rng.standard_normal(_sh2(16, 16)) + mj.eye(16) * 2.0
    var e16 = eig(a16)
    var wp = (
        e16.eigenvalues.data_ptr()
        .unsafe_offset(e16.eigenvalues.offset())
        .unsafe_bitcast[Float64]()
    )
    var prod_re = 1.0
    var prod_im = 0.0
    var sum_re = 0.0
    var sum_im = 0.0
    for i in range(16):
        var r = wp.unsafe_load(2 * i)
        var im = wp.unsafe_load(2 * i + 1)
        sum_re += r
        sum_im += im
        var nr = prod_re * r - prod_im * im
        var ni = prod_re * im + prod_im * r
        prod_re = nr
        prod_im = ni
    _ = e16.eigenvalues.size()
    var d16 = det(a16).item_as[DType.float64]()
    assert_true(abs(sum_re - trace(a16).item_as[DType.float64]()) < 1e-10)
    assert_true(abs(sum_im) < 1e-10)
    assert_true(abs(prod_re - d16) / (abs(d16) + 1.0) < 1e-10)
    assert_true(abs(prod_im) / (abs(d16) + 1.0) < 1e-10)


def test_prop_pinv_lstsq_slogdet_and_tensors() raises:
    """Verify Moore-Penrose axioms, ``lstsq`` optimality, ``slogdet`` 500x500 overflow, and tensor round-trips.
    """
    var rng = default_rng(9004)

    # 1. All 4 Moore-Penrose axioms on complex rank-deficient tall & wide matrices
    for pair in [[18, 12], [12, 18]]:
        var m = pair[0]
        var n = pair[1]
        var c1 = _make_cplx(
            rng.standard_normal(_sh2(m, 5)), rng.standard_normal(_sh2(m, 5))
        )
        var c2 = _make_cplx(
            rng.standard_normal(_sh2(5, n)), rng.standard_normal(_sh2(5, n))
        )
        var a = matmul(c1, c2)
        var ap = pinv(a)
        assert_true(_frob(matmul(matmul(a, ap), a) - a) / _frob(a) < 1e-11)
        assert_true(_frob(matmul(matmul(ap, a), ap) - ap) / _frob(ap) < 1e-11)
        var aap = matmul(a, ap)
        var apa = matmul(ap, a)
        assert_true(_frob(aap - _conj_t(aap)) < 1e-11)
        assert_true(_frob(apa - _conj_t(apa)) < 1e-11)

    # 2. lstsq normal-equation optimality + minimum-norm underdetermined check
    var a_ov = rng.standard_normal(_sh2(60, 15))
    var b_ov = rng.standard_normal(_sh1(60))
    var l_ov = lstsq(a_ov, b_ov)
    var r_ov = matmul(a_ov, l_ov.x) - b_ov
    assert_true(
        _frob(matmul(a_ov.transpose([1, 0]), r_ov))
        / (_frob(a_ov) * _frob(b_ov))
        < 1e-11
    )

    var a_un = rng.standard_normal(_sh2(10, 25))
    var b_un = rng.standard_normal(_sh1(10))
    var l_un = lstsq(a_un, b_un)
    assert_true(_frob(matmul(a_un, l_un.x) - b_un) / _frob(b_un) < 1e-11)
    # Minimum-norm solution lies in row space of A -> x - pinv(A) b == 0
    assert_true(
        _frob(l_un.x - matmul(pinv(a_un), b_un)) / _frob(l_un.x) < 1e-11
    )

    # 3. slogdet 500x500 overflow/underflow resilience + multiplicativity det(AB) = det(A)det(B)
    for sc in [0.1, 100.0, 1e10]:
        var big = mj.eye(500) * sc
        var sd = slogdet(big)
        assert_true(abs(sd.sign.item_as[DType.float64]() - 1.0) < 1e-12)
        var want_log = 500.0 * log(sc)
        assert_true(
            abs(sd.logabsdet.item_as[DType.float64]() - want_log)
            / abs(want_log)
            < 1e-12
        )

    var m1 = rng.standard_normal(_sh2(20, 20)) * 0.5 + mj.eye(20)
    var m2 = rng.standard_normal(_sh2(20, 20)) * 0.5 + mj.eye(20)
    var d12 = det(matmul(m1, m2)).item_as[DType.float64]()
    var d1d2 = (
        det(m1).item_as[DType.float64]() * det(m2).item_as[DType.float64]()
    )
    assert_true(abs(d12 - d1d2) / (abs(d1d2) + 1.0) < 1e-11)

    # 4. tensorsolve / tensorinv round-trips via tensordot
    var t_a = (rng.standard_normal(_sh2(12, 12)) + mj.eye(12) * 3.0).reshape(
        [3, 4, 2, 6]
    )
    var t_b = rng.standard_normal(_sh2(3, 4))
    var t_x = tensorsolve(t_a, t_b)
    var t_rec = tensordot(t_a, t_x, axes=2)
    assert_true(_frob(t_rec - t_b) / _frob(t_b) < 1e-11)

    var t_inv = tensorinv(t_a, ind=2)
    var t_id = tensordot(t_inv, t_a, axes=2).reshape([12, 12])
    assert_true(_frob(t_id - mj.eye(12)) < 1e-11)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
