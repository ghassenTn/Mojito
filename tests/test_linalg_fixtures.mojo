"""Step 19 (LA-3) golden differential fixture runner (3,092 NumPy 2.5.5 cases).

Executes every case in ``tests/fixtures/step19.txt`` generated under the
authoritative NumPy 2.5.5 / CPython 3.14.0 oracle, verifying ``expect_close``
values, canonicalized/invariant decomposition residuals, and verbatim
NumPy 2.5.5 error strings.
"""

from std.collections import List
from std.math import abs, sqrt
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_true

from fixture_io import (
    CloseExpectation,
    FixtureCase,
    close_matches,
    load_fixtures,
    parse_decimal,
    parse_int_list,
)
import mojito as mj
from mojito.array import NDArray, empty, zeros
from mojito.casting import ORDER_C, ORDER_F
from mojito.dtype import DTypeCode, DTypeDesc, dtype_from_name
from mojito.linalg import (
    cholesky,
    cond,
    cross,
    det,
    diagonal,
    eig,
    eigh,
    eigvals,
    eigvalsh,
    inv,
    lstsq,
    matmul,
    matrix_norm,
    matrix_power,
    matrix_rank,
    matrix_transpose,
    multi_dot,
    norm,
    outer,
    pinv,
    qr,
    qr_r,
    qr_raw,
    slogdet,
    solve,
    svd,
    svdvals,
    tensordot,
    tensorinv,
    tensorsolve,
    trace,
    vector_norm,
)


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F16 = DTypeDesc(DTypeCode.FLOAT16)
comptime I32 = DTypeDesc(DTypeCode.INT32)
comptime C128 = DTypeDesc(DTypeCode.COMPLEX128)
comptime BOOL_DT = DTypeDesc(DTypeCode.BOOL)


# ---------------------------------------------------------------------------
# Hex/token decoding and float64 comparison helpers
# ---------------------------------------------------------------------------


def _nibble(c: Int) raises -> UInt8:
    if c >= 48 and c <= 57:
        return UInt8(c - 48)
    if c >= 97 and c <= 102:
        return UInt8(c - 87)
    if c >= 65 and c <= 70:
        return UInt8(c - 55)
    raise Error(String("fixture: invalid hex byte ", c))


def _parse_hex(text: String) raises -> List[UInt8]:
    var result = List[UInt8]()
    var length = text.byte_length()
    if length == 0:
        return result^
    for i in range(0, length, 2):
        var hi = _nibble(ord(text[byte=i]))
        var lo = _nibble(ord(text[byte=i + 1]))
        result.append((hi << 4) | lo)
    return result^


def _parse_x_shape(text: String) raises -> List[Int]:
    var s = String(String(text).strip())
    var out = List[Int]()
    if s == "()" or s == "":
        return out^
    for part in s.split("x"):
        out.append(Int(String(String(part).strip())))
    return out^


def _decode_token(token: String) raises -> NDArray:
    """Decode ``dtype:shape:hex[:F]`` into an owning ``NDArray``."""
    var parts = token.split(":")
    var dt = DTypeDesc(dtype_from_name(String(parts[0])))
    var shape = parse_int_list(String(parts[1]))
    var raw = _parse_hex(String(parts[2])) if len(parts) >= 3 else List[UInt8]()
    var is_f = len(parts) >= 4 and String(parts[3]) == "F"
    var arr = empty(shape, dt, order=ORDER_C)
    var p = arr.data_ptr().unsafe_offset(arr.offset())
    for i in range(len(raw)):
        p.unsafe_store(i, raw[i])
    _ = arr.size()
    if is_f:
        return arr.astype(dt, order="F", casting="unsafe", copy=True)
    return arr^


def _decode_close_array(exp: CloseExpectation) raises -> NDArray:
    var dt = DTypeDesc(dtype_from_name(exp.dtype))
    var raw = _parse_hex(exp.payload)
    var arr = empty(exp.shape, dt, order=ORDER_C)
    var p = arr.data_ptr().unsafe_offset(arr.offset())
    for i in range(len(raw)):
        p.unsafe_store(i, raw[i])
    _ = arr.size()
    return arr^


def _as_flat_f64_scalars(arr: NDArray) raises -> List[Float64]:
    """Flatten any NDArray (real, integer, bool, or interleaved complex) to ``List[Float64]``.
    """
    var code = arr.dtype().code
    var is_cplx = code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128
    var work = arr.astype(C128 if is_cplx else F64).copy()
    var count = work.size() * (2 if is_cplx else 1)
    var out = List[Float64](capacity=count)
    var p = (
        work.data_ptr().unsafe_offset(work.offset()).unsafe_bitcast[Float64]()
    )
    for i in range(count):
        out.append(p.unsafe_load(i))
    _ = work.size()
    return out^


def _assert_shape_equal(
    arr: NDArray, imm expected: List[Int], label: String
) raises:
    assert_equal(arr.ndim(), len(expected), String(label, " ndim"))
    for i in range(len(expected)):
        assert_equal(
            arr.shape(i), expected[i], String(label, " shape[", i, "]")
        )


def _assert_close_exp(
    actual: NDArray, exp: CloseExpectation, label: String
) raises:
    assert_equal(actual.dtype().name(), exp.dtype, String(label, " dtype"))
    _assert_shape_equal(actual, exp.shape, label)
    if actual.size() == 0:
        return
    var want_arr = _decode_close_array(exp)
    var got_vals = _as_flat_f64_scalars(actual)
    var want_vals = _as_flat_f64_scalars(want_arr)
    # Handle +/-inf exact matching before close_matches (inf - inf = nan)
    var inf_v = Float64(1.0) / Float64(0.0)
    var g_fin = List[Float64](capacity=len(got_vals))
    var w_fin = List[Float64](capacity=len(want_vals))
    for i in range(len(want_vals)):
        var w = want_vals[i]
        var g = got_vals[i]
        if abs(w) == inf_v or abs(g) == inf_v:
            assert_true(
                w == g,
                String(label, " inf mismatch at ", i, ": got=", g, " want=", w),
            )
        else:
            g_fin.append(g)
            w_fin.append(w)
    if len(w_fin) > 0:
        assert_true(
            close_matches(g_fin, w_fin, exp.rtol, exp.atol),
            String(
                label,
                " value mismatch (rtol=",
                exp.rtol,
                ", atol=",
                exp.atol,
                ")",
            ),
        )


def _canon_qr_in_place(
    q: NDArray, r: NDArray
) raises -> Tuple[NDArray, NDArray]:
    """Canonicalize signs/phases of ``(Q, R)`` matching ``gen_fixtures._step19_canon_qr``.
    """
    var is_cplx = (
        q.dtype().code == DTypeCode.COMPLEX64
        or q.dtype().code == DTypeCode.COMPLEX128
    )
    var work_dt = C128 if is_cplx else F64
    var qw = q.astype(work_dt).copy()
    var rw = r.astype(work_dt).copy()
    var nd = qw.ndim()
    var m = qw.shape(nd - 2)
    var mq = qw.shape(nd - 1)
    var mr = rw.shape(nd - 2)
    var n = rw.shape(nd - 1)
    var k = mq if mq < mr else mr
    if n < k:
        k = n
    var batch_count = 1
    for d in range(nd - 2):
        batch_count *= qw.shape(d)
    var qp = qw.data_ptr().unsafe_offset(qw.offset()).unsafe_bitcast[Float64]()
    var rp = rw.data_ptr().unsafe_offset(rw.offset()).unsafe_bitcast[Float64]()
    if not is_cplx:
        for b in range(batch_count):
            var qb = b * m * mq
            var rb = b * mr * n
            for i in range(k):
                var d = rp.unsafe_load(rb + i * n + i)
                var mag = abs(d)
                var ph = (d / mag) if mag > 1e-9 else 1.0
                for row in range(m):
                    qp.unsafe_store(
                        qb + row * mq + i,
                        qp.unsafe_load(qb + row * mq + i) * ph,
                    )
                for col in range(n):
                    rp.unsafe_store(
                        rb + i * n + col, rp.unsafe_load(rb + i * n + col) * ph
                    )
    else:
        for b in range(batch_count):
            var qb = 2 * b * m * mq
            var rb = 2 * b * mr * n
            for i in range(k):
                var didx = rb + 2 * (i * n + i)
                var dr = rp.unsafe_load(didx)
                var di = rp.unsafe_load(didx + 1)
                var mag = sqrt(dr * dr + di * di)
                var phr = (dr / mag) if mag > 1e-9 else 1.0
                var phi = (di / mag) if mag > 1e-9 else 0.0
                for row in range(m):
                    var qidx = qb + 2 * (row * mq + i)
                    var qr_v = qp.unsafe_load(qidx)
                    var qi_v = qp.unsafe_load(qidx + 1)
                    qp.unsafe_store(qidx, qr_v * phr - qi_v * phi)
                    qp.unsafe_store(qidx + 1, qr_v * phi + qi_v * phr)
                for col in range(n):
                    var ridx = rb + 2 * (i * n + col)
                    var rr_v = rp.unsafe_load(ridx)
                    var ri_v = rp.unsafe_load(ridx + 1)
                    # multiply by conj(phase) = phr - i*phi
                    rp.unsafe_store(ridx, rr_v * phr + ri_v * phi)
                    rp.unsafe_store(ridx + 1, ri_v * phr - rr_v * phi)
    _ = qw.size()
    _ = rw.size()
    return (qw.astype(q.dtype()), rw.astype(r.dtype()))


def _assert_eigs_multiset_close(
    got: NDArray, exp: CloseExpectation, label: String
) raises:
    """Compare unordered batched complex eigenvalues by greedy min-distance match.
    """
    assert_equal(got.dtype().name(), exp.dtype, String(label, " dtype"))
    _assert_shape_equal(got, exp.shape, label)
    if got.size() == 0:
        return
    var want = _decode_close_array(exp)
    var gw = got.astype(C128).copy()
    var ww = want.astype(C128).copy()
    var nd = gw.ndim()
    var m = gw.shape(nd - 1)
    var batch = gw.size() // m
    var gp = gw.data_ptr().unsafe_offset(gw.offset()).unsafe_bitcast[Float64]()
    var wp = ww.data_ptr().unsafe_offset(ww.offset()).unsafe_bitcast[Float64]()
    for b in range(batch):
        var used = List[Bool](length=m, fill=False)
        var max_mag: Float64 = 0.0
        for i in range(m):
            var wr = wp.unsafe_load(2 * (b * m + i))
            var wi = wp.unsafe_load(2 * (b * m + i) + 1)
            var mg = sqrt(wr * wr + wi * wi)
            if mg > max_mag:
                max_mag = mg
        var tol = exp.atol * 10.0 + exp.rtol * 10.0 * (max_mag + 1.0)
        for i in range(m):
            var gr = gp.unsafe_load(2 * (b * m + i))
            var gi = gp.unsafe_load(2 * (b * m + i) + 1)
            var best_j = -1
            var best_d = Float64(1e300)
            for j in range(m):
                if not used[j]:
                    var wr = wp.unsafe_load(2 * (b * m + j))
                    var wi = wp.unsafe_load(2 * (b * m + j) + 1)
                    var d = sqrt((gr - wr) * (gr - wr) + (gi - wi) * (gi - wi))
                    if d < best_d:
                        best_d = d
                        best_j = j
            assert_true(
                best_j >= 0 and best_d <= tol,
                String(label, " eig mismatch dist=", best_d, " tol=", tol),
            )
            used[best_j] = True
    _ = gw.size()
    _ = ww.size()


def _parse_int_csv(text: String) raises -> List[Int]:
    var out = List[Int]()
    for p in text.split(","):
        out.append(Int(String(String(p).strip())))
    return out^


def _parse_float_tok(text: String) raises -> Float64:
    if text == "inf":
        return Float64(1.0) / Float64(0.0)
    if text == "-inf":
        return Float64(-1.0) / Float64(0.0)
    return parse_decimal(text)


# ---------------------------------------------------------------------------
# Error-case dispatcher matching gen_fixtures._generate_step19 section 12
# ---------------------------------------------------------------------------


def _run_err_tag(tag: String) raises:
    var f16_22 = mj.eye(2).astype(F16)
    var f16_2 = mj.ones([2]).astype(F16)
    var nan_v = Float64(0.0) / Float64(0.0)
    var inf_v = Float64(1.0) / Float64(0.0)
    var nan22 = empty([2, 2], F64)
    var np_p = (
        nan22.data_ptr().unsafe_offset(nan22.offset()).unsafe_bitcast[Float64]()
    )
    np_p.unsafe_store(0, 1.0)
    np_p.unsafe_store(1, nan_v)
    np_p.unsafe_store(2, 0.0)
    np_p.unsafe_store(3, 1.0)
    var inf22 = empty([2, 2], F64)
    var ip_p = (
        inf22.data_ptr().unsafe_offset(inf22.offset()).unsafe_bitcast[Float64]()
    )
    ip_p.unsafe_store(0, 1.0)
    ip_p.unsafe_store(1, inf_v)
    ip_p.unsafe_store(2, 0.0)
    ip_p.unsafe_store(3, 1.0)
    var s0 = mj.ones([1]).reshape([])
    _ = nan22.size()
    _ = inf22.size()

    if tag == "f16_solve":
        _ = solve(f16_22, f16_2)
    elif tag == "f16_inv":
        _ = inv(f16_22)
    elif tag == "f16_det":
        _ = det(f16_22)
    elif tag == "f16_slogdet":
        _ = slogdet(f16_22)
    elif tag == "f16_cholesky":
        _ = cholesky(f16_22)
    elif tag == "f16_qr":
        _ = qr(f16_22)
    elif tag == "f16_qr_r":
        _ = qr_r(f16_22)
    elif tag == "f16_qr_raw":
        _ = qr_raw(f16_22)
    elif tag == "f16_svd":
        _ = svd(f16_22)
    elif tag == "f16_svdvals":
        _ = svdvals(f16_22)
    elif tag == "f16_eigh":
        _ = eigh(f16_22)
    elif tag == "f16_eigvalsh":
        _ = eigvalsh(f16_22)
    elif tag == "f16_eig":
        _ = eig(f16_22)
    elif tag == "f16_eigvals":
        _ = eigvals(f16_22)
    elif tag == "f16_pinv":
        _ = pinv(f16_22)
    elif tag == "f16_lstsq":
        _ = lstsq(f16_22, f16_2)
    elif tag == "f16_cond":
        _ = cond(f16_22)
    elif tag == "f16_matrix_rank":
        _ = matrix_rank(f16_22)
    elif tag == "f16_norm2":
        _ = norm(f16_22, 2)
    elif tag == "f16_mpow_neg":
        _ = matrix_power(f16_22, -1)
    elif tag == "inv_0d":
        _ = inv(s0)
    elif tag == "inv_1d":
        _ = inv(mj.ones([3]))
    elif tag == "det_1d":
        _ = det(mj.ones([3]))
    elif tag == "slogdet_1d":
        _ = slogdet(mj.ones([3]))
    elif tag == "chol_1d":
        _ = cholesky(mj.ones([3]))
    elif tag == "qr_1d":
        _ = qr(mj.ones([3]))
    elif tag == "svd_1d":
        _ = svd(mj.ones([3]))
    elif tag == "svdvals_1d":
        _ = svdvals(mj.ones([3]))
    elif tag == "eigh_1d":
        _ = eigh(mj.ones([3]))
    elif tag == "eig_1d":
        _ = eig(mj.ones([3]))
    elif tag == "pinv_1d":
        _ = pinv(mj.ones([3]))
    elif tag == "cond_1d":
        _ = cond(mj.ones([3]))
    elif tag == "mpow_1d":
        _ = matrix_power(mj.ones([3]), 2)
    elif tag == "lstsq_a_1d":
        _ = lstsq(mj.ones([3]), mj.ones([3]))
    elif tag == "lstsq_a_3d":
        _ = lstsq(mj.ones([2, 2, 2]), mj.ones([2, 2]))
    elif tag == "lstsq_b_0d":
        _ = lstsq(mj.eye(2), s0)
    elif tag == "lstsq_b_3d":
        _ = lstsq(mj.eye(2), mj.ones([2, 2, 2]))
    elif tag == "mdot_mid_1d":
        var arrs = List[NDArray]()
        arrs.append(mj.eye(2))
        arrs.append(mj.ones([2]))
        arrs.append(mj.eye(2))
        _ = multi_dot(arrs)
    elif tag == "inv_rect":
        _ = inv(mj.ones([2, 3]))
    elif tag == "det_rect":
        _ = det(mj.ones([2, 3]))
    elif tag == "slogdet_rect":
        _ = slogdet(mj.ones([3, 2]))
    elif tag == "chol_rect":
        _ = cholesky(mj.ones([2, 3]))
    elif tag == "solve_rect":
        _ = solve(mj.ones([2, 3]), mj.ones([2]))
    elif tag == "eigh_rect":
        _ = eigh(mj.ones([2, 3]))
    elif tag == "eigvalsh_rect":
        _ = eigvalsh(mj.ones([2, 3]))
    elif tag == "eig_rect":
        _ = eig(mj.ones([2, 3]))
    elif tag == "eigvals_rect":
        _ = eigvals(mj.ones([2, 3]))
    elif tag == "svd_herm_rect":
        _ = svd(mj.ones([2, 3]), hermitian=True)
    elif tag == "cond_p1_rect":
        _ = cond(mj.ones([2, 3]), 1)
    elif tag == "cond_fro_rect":
        _ = cond(mj.ones([2, 3]), "fro")
    elif tag == "mpow_rect":
        _ = matrix_power(mj.ones([2, 3]), 2)
    elif tag == "solve_sing":
        _ = solve(zeros([3, 3], F64), mj.ones([3]))
    elif tag == "solve_sing_c":
        _ = solve(zeros([2, 2], C128), mj.ones([2]).astype(C128))
    elif tag == "inv_sing":
        _ = inv(zeros([3, 3], F64))
    elif tag == "mpow_sing_neg":
        _ = matrix_power(zeros([2, 2], F64), -1)
    elif tag == "chol_neg":
        var m = empty([2, 2], F64)
        var p = m.data_ptr().unsafe_offset(m.offset()).unsafe_bitcast[Float64]()
        p.unsafe_store(0, -1.0)
        p.unsafe_store(1, 0.0)
        p.unsafe_store(2, 0.0)
        p.unsafe_store(3, 1.0)
        _ = m.size()
        _ = cholesky(m)
    elif tag == "chol_zero":
        _ = cholesky(zeros([2, 2], F64))
    elif tag == "chol_indef_up":
        var m = empty([2, 2], F64)
        var p = m.data_ptr().unsafe_offset(m.offset()).unsafe_bitcast[Float64]()
        p.unsafe_store(0, 1.0)
        p.unsafe_store(1, 2.0)
        p.unsafe_store(2, 2.0)
        p.unsafe_store(3, 1.0)
        _ = m.size()
        _ = cholesky(m, upper=True)
    elif tag == "chol_cplx_neg":
        var m = zeros([2, 2], C128)
        var p = m.data_ptr().unsafe_offset(m.offset()).unsafe_bitcast[Float64]()
        p.unsafe_store(0, -1.0)
        p.unsafe_store(6, 1.0)
        _ = m.size()
        _ = cholesky(m)
    elif tag == "eig_nan":
        _ = eig(nan22)
    elif tag == "eig_inf":
        _ = eig(inf22)
    elif tag == "eigvals_nan":
        _ = eigvals(nan22)
    elif tag == "eigvals_inf":
        _ = eigvals(inf22)
    elif tag == "svd_nan":
        _ = svd(nan22)
    elif tag == "svd_inf":
        _ = svd(inf22)
    elif tag == "svdvals_nan":
        _ = svdvals(nan22)
    elif tag == "svdvals_inf":
        _ = svdvals(inf22)
    elif tag == "lstsq_nan":
        _ = lstsq(nan22, mj.ones([2]))
    elif tag == "lstsq_inf":
        _ = lstsq(inf22, mj.ones([2]))
    elif tag == "lstsq_incompat":
        _ = lstsq(mj.ones([3, 2]), mj.ones([2]))
    elif tag == "cond_empty_00":
        _ = cond(zeros([0, 0], F64))
    elif tag == "cond_empty_03":
        _ = cond(zeros([0, 3], F64))
    elif tag == "cond_empty_30":
        _ = cond(zeros([3, 0], F64))
    elif tag == "cond_empty_bat":
        _ = cond(zeros([2, 0, 0], F64))
    elif tag == "tensorsolve_shape":
        _ = tensorsolve(mj.ones([2, 3, 2]), mj.ones([2, 2]))
    elif tag == "solve_1d_mis":
        _ = solve(mj.eye(3), mj.ones([2]))
    elif tag == "solve_nd_mis":
        _ = solve(mj.eye(3), mj.ones([2, 4]))
    elif tag == "solve_0d_b":
        _ = solve(mj.eye(2), s0)
    elif tag == "qr_bad_mode":
        _ = qr(mj.eye(2), mode="invalid")
    elif tag == "eigh_bad_uplo":
        _ = eigh(mj.eye(2), UPLO="Z")
    elif tag == "eigvalsh_bad_uplo":
        _ = eigvalsh(mj.eye(2), UPLO="Z")
    elif tag == "pinv_both":
        _ = pinv(mj.eye(2), rcond=1e-5, rtol=1e-5)
    elif tag == "pinv_finfo_i32":
        _ = pinv(mj.eye(2).astype(I32), rtol_auto=True)
    elif tag == "pinv_finfo_bool":
        _ = pinv(mj.eye(2).astype(BOOL_DT), rtol_auto=True)
    elif tag == "rank_both":
        _ = matrix_rank(mj.eye(2), tol=1e-5, rtol=1e-5)
    elif tag == "cond_bad_p_int":
        _ = cond(mj.eye(2), 3)
    elif tag == "cond_bad_p_str":
        _ = cond(mj.eye(2), "bad")
    elif tag == "norm_vec_str":
        _ = norm(mj.ones([3]), "fro")
    elif tag == "norm_mat_num":
        _ = norm(mj.eye(2), 3)
    elif tag == "norm_mat_str":
        _ = norm(mj.eye(2), "bad")
    elif tag == "norm_dup_ax":
        _ = norm(mj.eye(2), 1, [0, 0])
    elif tag == "norm_0d_ord":
        _ = norm(s0, 2)
    elif tag == "norm_3d_ord":
        _ = norm(mj.ones([2, 2, 2]), 2)
    elif tag == "norm_3ax":
        _ = norm(mj.ones([2, 2, 2]), axis=[0, 1, 2])
    elif tag == "norm_min_empty_vec":
        _ = norm(zeros([0], F64), -inf_v)
    elif tag == "norm_min_empty_m2":
        _ = norm(zeros([0, 3], F64), -2)
    elif tag == "norm_min_empty_m1":
        _ = norm(zeros([3, 0], F64), -1)
    elif tag == "norm_min_empty_minf":
        _ = norm(zeros([0, 3], F64), -inf_v)
    elif tag == "mnorm_0d":
        _ = matrix_norm(s0)
    elif tag == "mnorm_1d":
        _ = matrix_norm(mj.ones([3]))
    elif tag == "mdot_0":
        _ = multi_dot(List[NDArray]())
    elif tag == "mdot_1":
        var one = List[NDArray]()
        one.append(mj.eye(2))
        _ = multi_dot(one)
    elif tag == "tensorinv_ind0":
        _ = tensorinv(mj.eye(2), ind=0)
    elif tag == "tensorinv_indneg":
        _ = tensorinv(mj.eye(2), ind=-1)
    elif tag == "outer_2d_1d":
        _ = outer(mj.eye(2), mj.ones([2]))
    elif tag == "outer_1d_0d":
        _ = outer(mj.ones([2]), s0)
    elif tag == "mT_0d":
        _ = matrix_transpose(s0)
    elif tag == "mT_1d":
        _ = matrix_transpose(mj.ones([3]))
    elif tag == "cross_2_3":
        _ = cross(mj.ones([2]), mj.ones([3]))
    elif tag == "cross_3_4":
        _ = cross(mj.ones([3]), mj.ones([4]))
    elif tag == "tensordot_mis":
        _ = tensordot(mj.ones([2, 3]), mj.ones([4, 2]), axes=1)
    else:
        raise Error(String("unknown linalg_err tag: ", tag))


# ---------------------------------------------------------------------------
# Main golden differential suite
# ---------------------------------------------------------------------------


def _run_norm_case(
    x: NDArray, o_tok: String, ax_tok: String, kd: Bool
) raises -> NDArray:
    if ax_tok == "none":
        if o_tok == "none":
            return norm(x, axis=None, keepdims=kd)
        if o_tok.startswith("i:"):
            return norm(x, Int(String(o_tok[byte=2:])), axis=None, keepdims=kd)
        if o_tok.startswith("f:"):
            return norm(
                x,
                _parse_float_tok(String(o_tok[byte=2:])),
                axis=None,
                keepdims=kd,
            )
        return norm(x, String(o_tok[byte=2:]), axis=None, keepdims=kd)
    if ax_tok.find(",") >= 0:
        var axes = _parse_int_csv(ax_tok)
        if o_tok == "none":
            return norm(x, axis=axes, keepdims=kd)
        if o_tok.startswith("i:"):
            return norm(x, Int(String(o_tok[byte=2:])), axes, keepdims=kd)
        if o_tok.startswith("f:"):
            return norm(
                x, _parse_float_tok(String(o_tok[byte=2:])), axes, keepdims=kd
            )
        return norm(x, String(o_tok[byte=2:]), axes, keepdims=kd)
    var ax = Int(ax_tok)
    if o_tok == "none":
        return norm(x, axis=ax, keepdims=kd)
    if o_tok.startswith("i:"):
        return norm(x, Int(String(o_tok[byte=2:])), axis=ax, keepdims=kd)
    if o_tok.startswith("f:"):
        return norm(
            x, _parse_float_tok(String(o_tok[byte=2:])), axis=ax, keepdims=kd
        )
    return norm(x, String(o_tok[byte=2:]), axis=ax, keepdims=kd)


def test_step19_linalg_golden_fixtures() raises:
    """Execute all 3,092 NumPy 2.5.5 golden cases in ``tests/fixtures/step19.txt``.
    """
    var fixture = load_fixtures("tests/fixtures/step19.txt")
    var total = len(fixture.cases)
    assert_true(total >= 2600, String("expected >=2600 cases, got ", total))

    for idx in range(total):
        ref c = fixture.cases[idx]
        var op = c.name
        var label = String("case#", idx, ":", op)

        if op == "solve":
            var a = _decode_token(c.arg(0))
            var b = _decode_token(c.arg(1))
            _assert_close_exp(
                solve(a, b), c.expect_close("expect_close"), label
            )
        elif op == "inv":
            var a = _decode_token(c.arg(0))
            _assert_close_exp(inv(a), c.expect_close("expect_close"), label)
        elif op == "matrix_power":
            var a = _decode_token(c.arg(0))
            var p = Int(c.arg(1))
            _assert_close_exp(
                matrix_power(a, p), c.expect_close("expect_close"), label
            )
        elif op == "tensorsolve":
            var a = _decode_token(c.arg(0))
            var b = _decode_token(c.arg(1))
            var ax_s = c.arg(2)
            var out: NDArray
            if ax_s == "none":
                out = tensorsolve(a, b)
            else:
                out = tensorsolve(a, b, _parse_int_csv(ax_s))
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "tensorinv":
            var a = _decode_token(c.arg(0))
            var ind = Int(c.arg(1))
            _assert_close_exp(
                tensorinv(a, ind=ind), c.expect_close("expect_close"), label
            )
        elif op == "det":
            var a = _decode_token(c.arg(0))
            _assert_close_exp(det(a), c.expect_close("expect_close"), label)
        elif op == "slogdet":
            var a = _decode_token(c.arg(0))
            var res = slogdet(a)
            _assert_close_exp(
                res.sign,
                c.expect_close("expect_close_1"),
                String(label, ".sign"),
            )
            _assert_close_exp(
                res.logabsdet,
                c.expect_close("expect_close_2"),
                String(label, ".logabsdet"),
            )
        elif op == "cholesky":
            var a = _decode_token(c.arg(0))
            var up = c.arg(1) == "1"
            _assert_close_exp(
                cholesky(a, upper=up), c.expect_close("expect_close"), label
            )
        elif op == "qr":
            var a = _decode_token(c.arg(0))
            var mode = c.arg(1)
            var res = qr(a, mode=mode)
            var exp_q = c.expect_close("expect_close_1")
            var exp_r = c.expect_close("expect_close_2")
            var canon = _canon_qr_in_place(res.Q, res.R)
            _assert_close_exp(canon[1], exp_r, String(label, ".R"))
            var m = res.Q.shape(res.Q.ndim() - 2)
            var n = res.R.shape(res.R.ndim() - 1)
            if mode == "complete" and m > n:
                assert_equal(res.Q.dtype().name(), exp_q.dtype)
                _assert_shape_equal(res.Q, exp_q.shape, String(label, ".Q"))
                # Check reconstruction Q @ R == A
                var rec = matmul(res.Q, res.R)
                var aw = a.astype(res.Q.dtype())
                var na = norm(aw).astype(F64).item_as[DType.float64]() + 1.0
                var tol = 5e-3 if (
                    res.Q.dtype().code == DTypeCode.FLOAT32
                    or res.Q.dtype().code == DTypeCode.COMPLEX64
                ) else 1e-10
                assert_true(
                    norm(rec - aw).astype(F64).item_as[DType.float64]() / na
                    < tol,
                    String(label, " recon"),
                )
            else:
                _assert_close_exp(canon[0], exp_q, String(label, ".Q"))
        elif op == "qr_prop":
            var a = _decode_token(c.arg(0))
            var res = qr(a, mode=c.arg(1))
            var exp_q = c.expect_close("expect_close_1")
            var exp_r = c.expect_close("expect_close_2")
            assert_equal(res.Q.dtype().name(), exp_q.dtype)
            _assert_shape_equal(res.Q, exp_q.shape, String(label, ".Q"))
            _assert_shape_equal(res.R, exp_r.shape, String(label, ".R"))
            var aw = a.astype(res.Q.dtype())
            var na = norm(aw).astype(F64).item_as[DType.float64]() + 1.0
            var tol = 5e-3 if (
                res.Q.dtype().code == DTypeCode.FLOAT32
                or res.Q.dtype().code == DTypeCode.COMPLEX64
            ) else 1e-10
            assert_true(
                norm(matmul(res.Q, res.R) - aw)
                .astype(F64)
                .item_as[DType.float64]()
                / na
                < tol,
                String(label, " recon"),
            )
        elif op == "qr_r":
            var a = _decode_token(c.arg(0))
            var r_got = qr_r(a)
            var exp_r = c.expect_close("expect_close")
            var eye_dummy = mj.eye(r_got.shape(r_got.ndim() - 2)).astype(
                r_got.dtype()
            )
            var canon = _canon_qr_in_place(eye_dummy, r_got)
            _assert_close_exp(canon[1], exp_r, label)
        elif op == "qr_raw":
            var a = _decode_token(c.arg(0))
            var res = qr_raw(a)
            _assert_close_exp(
                res.h, c.expect_close("expect_close_1"), String(label, ".h")
            )
            _assert_close_exp(
                res.tau, c.expect_close("expect_close_2"), String(label, ".tau")
            )
        elif op == "svd":
            var a = _decode_token(c.arg(0))
            var fm = c.arg(1) == "1"
            var herm = c.arg(2) == "1"
            var res = svd(a, full_matrices=fm, hermitian=herm)
            _assert_close_exp(
                res.S, c.expect_close("expect_close"), String(label, ".S")
            )
            var u_sh = parse_int_list(c.expect_value("expect_u_shape"))
            var vh_sh = parse_int_list(c.expect_value("expect_vh_shape"))
            var uv_dt = c.expect_value("expect_uv_dtype")
            assert_equal(res.U.dtype().name(), uv_dt, String(label, ".U dtype"))
            assert_equal(
                res.Vh.dtype().name(), uv_dt, String(label, ".Vh dtype")
            )
            _assert_shape_equal(res.U, u_sh, String(label, ".U"))
            _assert_shape_equal(res.Vh, vh_sh, String(label, ".Vh"))
        elif op == "svdvals":
            var a = _decode_token(c.arg(0))
            var herm = c.arg(1) == "1"
            _assert_close_exp(
                svdvals(a, hermitian=herm),
                c.expect_close("expect_close"),
                label,
            )
        elif op == "eigh":
            var a = _decode_token(c.arg(0))
            var uplo = c.arg(1)
            var res = eigh(a, UPLO=uplo)
            _assert_close_exp(
                res.eigenvalues,
                c.expect_close("expect_close"),
                String(label, ".w"),
            )
            assert_equal(
                res.eigenvectors.dtype().name(),
                c.expect_value("expect_v_dtype"),
                String(label, ".v dtype"),
            )
        elif op == "eigvalsh":
            var a = _decode_token(c.arg(0))
            var uplo = c.arg(1)
            _assert_close_exp(
                eigvalsh(a, UPLO=uplo), c.expect_close("expect_close"), label
            )
        elif op == "eig":
            var a = _decode_token(c.arg(0))
            var res = eig(a)
            _assert_eigs_multiset_close(
                res.eigenvalues,
                c.expect_close("expect_close"),
                String(label, ".w"),
            )
            assert_equal(
                res.eigenvectors.dtype().name(),
                c.expect_value("expect_v_dtype"),
                String(label, ".v dtype"),
            )
        elif op == "eigvals":
            var a = _decode_token(c.arg(0))
            _assert_eigs_multiset_close(
                eigvals(a), c.expect_close("expect_close"), label
            )
        elif op == "lstsq":
            var a = _decode_token(c.arg(0))
            var b = _decode_token(c.arg(1))
            var rc_s = c.arg(2)
            var res = lstsq(a, b) if rc_s == "none" else lstsq(
                a, b, rcond=parse_decimal(rc_s)
            )
            _assert_close_exp(
                res.x, c.expect_close("expect_close_1"), String(label, ".x")
            )
            _assert_close_exp(
                res.residuals,
                c.expect_close("expect_close_2"),
                String(label, ".res"),
            )
            assert_equal(
                res.rank, c.expect_int("expect_rank"), String(label, ".rank")
            )
            _assert_close_exp(
                res.s, c.expect_close("expect_close_3"), String(label, ".s")
            )
        elif op == "pinv":
            var a = _decode_token(c.arg(0))
            var rc_s = c.arg(1)
            var herm = c.arg(2) == "1"
            var out: NDArray
            if rc_s == "default":
                out = pinv(a, hermitian=herm)
            elif rc_s == "rtol_auto":
                out = pinv(a, hermitian=herm, rtol_auto=True)
            elif rc_s.startswith("rcond:"):
                out = pinv(
                    a,
                    rcond=parse_decimal(String(rc_s[byte=6:])),
                    hermitian=herm,
                )
            else:
                out = pinv(
                    a, rtol=parse_decimal(String(rc_s[byte=5:])), hermitian=herm
                )
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "pinv_arr":
            var a = _decode_token(c.arg(0))
            var rc = _decode_token(c.arg(1))
            var out = pinv(a, rc) if c.arg(2) == "rcond" else pinv(a, rtol=rc)
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "matrix_rank":
            var a = _decode_token(c.arg(0))
            var t_s = c.arg(1)
            var herm = c.arg(2) == "1"
            var out: NDArray
            if t_s == "default":
                out = matrix_rank(a, hermitian=herm)
            elif t_s.startswith("tol:"):
                out = matrix_rank(
                    a, tol=parse_decimal(String(t_s[byte=4:])), hermitian=herm
                )
            else:
                out = matrix_rank(
                    a, rtol=parse_decimal(String(t_s[byte=5:])), hermitian=herm
                )
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "matrix_rank_arr":
            var a = _decode_token(c.arg(0))
            var t = _decode_token(c.arg(1))
            var out = matrix_rank(a, t) if c.arg(2) == "tol" else matrix_rank(
                a, rtol=t
            )
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "cond":
            var a = _decode_token(c.arg(0))
            var p_tok = c.arg(1)
            var out: NDArray
            if p_tok == "none":
                out = cond(a)
            elif p_tok.startswith("i:"):
                out = cond(a, Int(String(p_tok[byte=2:])))
            elif p_tok.startswith("f:"):
                out = cond(a, _parse_float_tok(String(p_tok[byte=2:])))
            else:
                out = cond(a, String(p_tok[byte=2:]))
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "norm":
            var x = _decode_token(c.arg(0))
            var out = _run_norm_case(x, c.arg(1), c.arg(2), c.arg(3) == "1")
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "matrix_norm":
            var x = _decode_token(c.arg(0))
            var o_tok = c.arg(1)
            var kd = c.arg(2) == "1"
            var out: NDArray
            if o_tok.startswith("i:"):
                out = matrix_norm(
                    x, keepdims=kd, ord=Int(String(o_tok[byte=2:]))
                )
            elif o_tok.startswith("f:"):
                out = matrix_norm(
                    x, keepdims=kd, ord=_parse_float_tok(String(o_tok[byte=2:]))
                )
            else:
                out = matrix_norm(x, keepdims=kd, ord=String(o_tok[byte=2:]))
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "vector_norm":
            var x = _decode_token(c.arg(0))
            var o_val = _parse_float_tok(String(c.arg(1)[byte=2:]))
            var ax_tok = c.arg(2)
            var kd = c.arg(3) == "1"
            var out: NDArray
            if ax_tok == "none":
                out = vector_norm(x, axis=None, keepdims=kd, ord=o_val)
            elif ax_tok.find(",") >= 0:
                out = vector_norm(
                    x, axis=_parse_int_csv(ax_tok), keepdims=kd, ord=o_val
                )
            else:
                out = vector_norm(x, axis=Int(ax_tok), keepdims=kd, ord=o_val)
            _assert_close_exp(out, c.expect_close("expect_close"), label)
        elif op == "outer":
            var x1 = _decode_token(c.arg(0))
            var x2 = _decode_token(c.arg(1))
            _assert_close_exp(
                outer(x1, x2), c.expect_close("expect_close"), label
            )
        elif op == "matrix_transpose":
            var x = _decode_token(c.arg(0))
            _assert_close_exp(
                matrix_transpose(x), c.expect_close("expect_close"), label
            )
        elif op == "diagonal":
            var x = _decode_token(c.arg(0))
            _assert_close_exp(
                diagonal(x, offset=Int(c.arg(1))),
                c.expect_close("expect_close"),
                label,
            )
        elif op == "trace":
            var x = _decode_token(c.arg(0))
            _assert_close_exp(
                trace(x, offset=Int(c.arg(1))),
                c.expect_close("expect_close"),
                label,
            )
        elif op == "cross":
            var x1 = _decode_token(c.arg(0))
            var x2 = _decode_token(c.arg(1))
            _assert_close_exp(
                cross(x1, x2, axis=Int(c.arg(2))),
                c.expect_close("expect_close"),
                label,
            )
        elif op == "multi_dot":
            var chain = List[NDArray]()
            for k in range(len(c.args)):
                chain.append(_decode_token(c.arg(k)))
            _assert_close_exp(
                multi_dot(chain), c.expect_close("expect_close"), label
            )
        elif op == "tensordot_i":
            var x1 = _decode_token(c.arg(0))
            var x2 = _decode_token(c.arg(1))
            _assert_close_exp(
                tensordot(x1, x2, axes=Int(c.arg(2))),
                c.expect_close("expect_close"),
                label,
            )
        elif op == "tensordot_l":
            var x1 = _decode_token(c.arg(0))
            var x2 = _decode_token(c.arg(1))
            var ax_a = _parse_int_csv(c.arg(2))
            var ax_b = _parse_int_csv(c.arg(3))
            _assert_close_exp(
                tensordot(x1, x2, axes_a=ax_a, axes_b=ax_b),
                c.expect_close("expect_close"),
                label,
            )
        elif op == "linalg_err":
            var tag = c.arg(0)
            var want_err = c.expect_value("expect_error")
            var got_err = String("")
            try:
                _run_err_tag(tag)
            except e:
                got_err = String(e)
            assert_equal(got_err, want_err, String(label, ":", tag))
        else:
            raise Error(String("unhandled step19 op: ", op))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
