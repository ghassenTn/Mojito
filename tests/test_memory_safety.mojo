"""Hardening gate (v1.3.1): memory safety, ASAP keep_alive, A1 overlap, P0 offset, and SBO.

Coverage:
* ``keep_alive`` destructor canary under ``-O3`` + regressions for previously
  live inline-call ASAP hazards (``mean``, ``variance``, ``stddev``,
  ``linspace``, ``repeat``);
* ``may_share_memory`` / ``buffers_overlap`` (Amendment A1) for distinct owned
  buffers, overlapping/disjoint views, zero-size slices, and overlapping
  ``unsafe_from_span`` buffers with distinct base pointers;
* aliasing protection across ``copyto``, slice assignment, binary/unary ufuncs
  (including ``where=`` aliasing ``out=``), ``concatenate``, ``matmul``, and
  ``Generator.permuted``;
* P0 double-offset regressions across non-zero-offset sliced views (including
  ``>= 16`` BLIS GEMM paths) for sorting and every ``mojito.linalg`` family;
* ``ArrayMeta`` SBO (``SBO_NDIM = 6``) and inline ``NDArray._meta`` layout
  verification across ``ndim = 0, 1, 2, 6, 7, 64`` plus destructor canaries.
"""

from std.collections import List, Optional
from std.complex import ComplexSIMD
from std.math import abs
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.sys import size_of
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from mojito import (
    ABI_VERSION,
    argpartition,
    argsort,
    linspace,
    may_share_memory,
    partition,
    searchsorted,
    sort,
    unsafe_from_span,
)
from mojito.array import NDArray, buffers_overlap, copyto, empty, full, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.indexing import IndexSpec, SliceSpec
from mojito.linalg import (
    cholesky,
    cond,
    cross,
    det,
    dot,
    eigh,
    eigvalsh,
    inv,
    lstsq,
    matmul,
    matrix_power,
    matrix_rank,
    norm,
    pinv,
    qr,
    slogdet,
    solve,
    svd,
    svdvals,
    vecdot,
)
from mojito.memory import Buffer, keep_alive
from mojito.meta import ArrayMeta, SBO_NDIM
from mojito.random import default_rng
from mojito.reduce import mean, stddev, variance
from mojito.shape import concatenate, repeat, reshape
from mojito.ufunc.binary import add
from mojito.ufunc.logical import logical_or
from mojito.ufunc.unary import logical_not


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F32 = DTypeDesc(DTypeCode.FLOAT32)
comptime C128 = DTypeDesc(DTypeCode.COMPLEX128)
comptime I64 = DTypeDesc(DTypeCode.INT64)
comptime BOOL = DTypeDesc(DTypeCode.BOOL)


def _assert_allclose(a: NDArray, b: NDArray, tol: Float64 = 1e-10) raises:
    assert_equal(a.ndim(), b.ndim())
    assert_equal(a.size(), b.size())
    for ax in range(a.ndim()):
        assert_equal(a.shape(ax), b.shape(ax))
    var fa = a.to_flat_list()
    var fb = b.to_flat_list()
    for i in range(len(fa)):
        var va = fa[i].as_complex128()
        var vb = fb[i].as_complex128()
        var diff_re = abs(va.re - vb.re)
        var diff_im = abs(va.im - vb.im)
        assert_true(
            diff_re <= tol and diff_im <= tol,
            String(
                "mismatch at ",
                i,
                ": diff_re=",
                diff_re,
                ", diff_im=",
                diff_im,
            ),
        )


def _assert_exact(a: NDArray, b: NDArray) raises:
    assert_equal(a.ndim(), b.ndim())
    assert_equal(a.size(), b.size())
    for ax in range(a.ndim()):
        assert_equal(a.shape(ax), b.shape(ax))
    var fa = a.to_flat_list()
    var fb = b.to_flat_list()
    for i in range(len(fa)):
        assert_equal(Int(fa[i].as_int64()), Int(fb[i].as_int64()))


# ---------------------------------------------------------------------------
# 1. keep_alive ASAP destruction canaries & live-site regressions
# ---------------------------------------------------------------------------


def _run_keep_alive_canary(probe: Pointer[Int, MutUntrackedOrigin]) raises:
    var buf = Buffer(64)
    buf.set_destructor_probe(probe)
    var p = buf.ptr
    p.unsafe_store(0, UInt8(0xAB))
    p.unsafe_store(63, UInt8(0xCD))
    # Owner must still be alive before keep_alive.
    assert_equal(probe.unsafe_load(0), 0)
    assert_equal(p.unsafe_load(0), UInt8(0xAB))
    assert_equal(p.unsafe_load(63), UInt8(0xCD))
    keep_alive(buf)


def test_keep_alive_canary_and_asap_sites() raises:
    var probe = unsafe_alloc[Int](1)
    probe.unsafe_store(0, 0)
    _run_keep_alive_canary(probe)
    assert_equal(probe.unsafe_load(0), 1)
    probe.unsafe_free()

    # Exercise previously hazardous inline-call ASAP paths under -O3 / ASan:
    # reduce.mean / variance / stddev, creation.linspace, shape.repeat.
    var base = empty(List[Int](length=2, fill=8), F64)
    for i in range(8):
        for j in range(8):
            base.set_item(Float64(i * 8 + j + 1), i, j)
    var m_all = mean(base)
    assert_true(abs(m_all.item().as_float64() - 32.5) < 1e-12)
    var m_ax0 = mean(base, axis=0)
    assert_equal(m_ax0.shape(0), 8)
    var v_ax1 = variance(base, axis=1)
    assert_equal(v_ax1.shape(0), 8)
    var s_all = stddev(base)
    assert_true(s_all.item().as_float64() > 0.0)

    var lin = linspace(0.0, 10.0, 21, True, Optional[DTypeDesc](F32))
    assert_equal(lin.size(), 21)
    assert_true(abs(lin.item(20).as_float64() - 10.0) < 1e-5)

    var transposed = base.transpose()
    var rep = repeat(transposed, 3, Optional[Int](0))
    assert_equal(rep.shape(0), 24)
    assert_equal(rep.shape(1), 8)
    assert_true(abs(rep.item(0, 1).as_float64() - 9.0) < 1e-12)


# ---------------------------------------------------------------------------
# 2. may_share_memory / buffers_overlap & unsafe_from_span A1 protection
# ---------------------------------------------------------------------------


def test_may_share_memory_owned_and_spans() raises:
    var a = zeros(List[Int](length=1, fill=16), I64)
    var b = zeros(List[Int](length=1, fill=16), I64)
    for i in range(16):
        a.set_item(i, i)

    # Distinct owned allocations: fast-exit False.
    assert_false(may_share_memory(a, b))
    assert_false(buffers_overlap(a, b))

    # Same buffer: overlapping vs disjoint vs zero-size slices.
    var s_lo = a[0:8]
    var s_hi = a[8:16]
    var s_mid = a[4:12]
    var s_empty = a[0:0]
    var s_rev = a[::-1]
    assert_false(may_share_memory(s_lo, s_hi))
    assert_true(may_share_memory(s_lo, s_mid))
    assert_true(may_share_memory(s_mid, s_hi))
    assert_true(may_share_memory(a, s_rev))
    assert_false(may_share_memory(s_empty, a))
    assert_false(may_share_memory(a, s_empty))

    # External unsafe_from_span buffers with distinct base pointers.
    var raw = unsafe_alloc[UInt8](16 * 8, alignment=64)
    for i in range(16):
        raw.unsafe_bitcast[Int64]().unsafe_store(i, Int64(i))

    var span_a = unsafe_from_span(
        raw, 10 * 8, List[Int](length=1, fill=10), None, I64
    )
    var span_overlap = unsafe_from_span(
        raw.unsafe_offset(4 * 8),
        10 * 8,
        List[Int](length=1, fill=10),
        None,
        I64,
    )
    var span_disjoint = unsafe_from_span(
        raw.unsafe_offset(10 * 8),
        6 * 8,
        List[Int](length=1, fill=6),
        None,
        I64,
    )
    assert_true(may_share_memory(span_a, span_overlap))
    assert_false(may_share_memory(span_a, span_disjoint))
    assert_true(may_share_memory(span_overlap, span_disjoint))

    # Owned NDArray vs unsafe_from_span wrapping its interior memory.
    var span_into_a = unsafe_from_span(
        a.data_ptr().unsafe_offset(2 * 8),
        6 * 8,
        List[Int](length=1, fill=6),
        None,
        I64,
    )
    assert_true(may_share_memory(a, span_into_a))
    assert_true(may_share_memory(span_into_a, a))
    assert_false(may_share_memory(b, span_into_a))

    keep_alive(a)
    keep_alive(span_a)
    keep_alive(span_overlap)
    keep_alive(span_disjoint)
    keep_alive(span_into_a)
    raw.unsafe_free()


def test_unsafe_from_span_aliasing_corruption_guards() raises:
    # 1. copyto with forward-shifted overlapping external spans.
    var raw = unsafe_alloc[UInt8](12 * 8, alignment=64)
    var raw_i64 = raw.unsafe_bitcast[Int64]()
    for i in range(12):
        raw_i64.unsafe_store(i, Int64(10 + i))

    var src = unsafe_from_span(
        raw, 8 * 8, List[Int](length=1, fill=8), None, I64
    )
    var dst = unsafe_from_span(
        raw.unsafe_offset(2 * 8),
        8 * 8,
        List[Int](length=1, fill=8),
        None,
        I64,
    )
    copyto(dst, src)
    for i in range(8):
        assert_equal(Int(dst.item(i).as_int64()), 10 + i)

    # 2. Slice assignment between overlapping spans.
    for i in range(12):
        raw_i64.unsafe_store(i, Int64(100 + i))
    var dst2 = unsafe_from_span(
        raw.unsafe_offset(3 * 8),
        8 * 8,
        List[Int](length=1, fill=8),
        None,
        I64,
    )
    var src2 = unsafe_from_span(
        raw, 8 * 8, List[Int](length=1, fill=8), None, I64
    )
    dst2[:] = src2
    for i in range(8):
        assert_equal(Int(dst2.item(i).as_int64()), 100 + i)

    # 3. Binary ufunc add with overlapping shifted span out=.
    for i in range(12):
        raw_i64.unsafe_store(i, Int64(i + 1))
    var u_src = unsafe_from_span(
        raw, 8 * 8, List[Int](length=1, fill=8), None, I64
    )
    var u_dst = unsafe_from_span(
        raw.unsafe_offset(2 * 8),
        8 * 8,
        List[Int](length=1, fill=8),
        None,
        I64,
    )
    var one = NDArray(1)
    _ = add(u_src, one, Optional[NDArray](u_dst))
    for i in range(8):
        assert_equal(Int(u_dst.item(i).as_int64()), i + 2)

    # 4. Ufunc where= aliasing out= with reversed layout (binary & unary).
    var mask = zeros(List[Int](length=1, fill=8), BOOL)
    mask.set_item(True, 0)
    mask.set_item(False, 1)
    mask.set_item(True, 2)
    mask.set_item(False, 3)
    mask.set_item(False, 4)
    mask.set_item(True, 5)
    mask.set_item(False, 6)
    mask.set_item(True, 7)
    var mask_rev_copy = mask[::-1].copy()
    var mask_expected = mask.copy()
    var trues = full(List[Int](length=1, fill=8), True, BOOL)
    _ = logical_or(
        mask_expected,
        trues,
        Optional[NDArray](mask_expected),
        Optional[NDArray](mask_rev_copy),
    )
    _ = logical_or(
        mask,
        trues,
        Optional[NDArray](mask),
        Optional[NDArray](mask[::-1]),
    )
    _assert_exact(mask, mask_expected)

    # Unary where= aliasing out= with reversed layout.
    var u_mask = zeros(List[Int](length=1, fill=6), BOOL)
    u_mask.set_item(True, 0)
    u_mask.set_item(True, 1)
    u_mask.set_item(False, 2)
    u_mask.set_item(False, 3)
    u_mask.set_item(True, 4)
    u_mask.set_item(False, 5)
    var u_mask_ref = u_mask.copy()
    var u_where_ref = u_mask[::-1].copy()
    _ = logical_not(
        u_mask_ref,
        Optional[NDArray](u_mask_ref),
        Optional[NDArray](u_where_ref),
    )
    _ = logical_not(
        u_mask,
        Optional[NDArray](u_mask),
        Optional[NDArray](u_mask[::-1]),
    )
    _assert_exact(u_mask, u_mask_ref)

    # 5. concatenate with overlapping external span out=.
    for i in range(12):
        raw_i64.unsafe_store(i, Int64(20 + i))
    var c_a = unsafe_from_span(
        raw, 4 * 8, List[Int](length=1, fill=4), None, I64
    )
    var c_b = unsafe_from_span(
        raw.unsafe_offset(4 * 8),
        4 * 8,
        List[Int](length=1, fill=4),
        None,
        I64,
    )
    var c_out = unsafe_from_span(
        raw.unsafe_offset(2 * 8),
        8 * 8,
        List[Int](length=1, fill=8),
        None,
        I64,
    )
    var c_list = List[NDArray]()
    c_list.append(c_a)
    c_list.append(c_b)
    _ = concatenate(c_list, Optional[Int](0), Optional[NDArray](c_out))
    for i in range(8):
        assert_equal(Int(c_out.item(i).as_int64()), 20 + i)

    # 6. matmul with overlapping external span out=.
    var mraw = unsafe_alloc[UInt8](32 * 8, alignment=64)
    var mf = mraw.unsafe_bitcast[Float64]()
    for i in range(32):
        mf.unsafe_store(i, Float64(i + 1) * 0.5)
    var m_shape = List[Int](length=2, fill=4)
    var ma = unsafe_from_span(mraw, 16 * 8, m_shape, None, F64)
    var mb = unsafe_from_span(
        mraw.unsafe_offset(8 * 8), 16 * 8, m_shape, None, F64
    )
    var mc_ref = matmul(ma.copy(), mb.copy())
    var mc_out = unsafe_from_span(
        mraw.unsafe_offset(4 * 8), 16 * 8, m_shape, None, F64
    )
    _ = matmul(ma, mb, Optional[NDArray](mc_out))
    _assert_allclose(mc_out, mc_ref, 1e-12)

    # 7. Generator.permuted with overlapping external span out=.
    for i in range(12):
        raw_i64.unsafe_store(i, Int64(i + 1))
    var p_src = unsafe_from_span(
        raw, 8 * 8, List[Int](length=1, fill=8), None, I64
    )
    var p_out = unsafe_from_span(
        raw.unsafe_offset(2 * 8),
        8 * 8,
        List[Int](length=1, fill=8),
        None,
        I64,
    )
    var rng1 = default_rng(12345)
    var p_ref = rng1.permuted(p_src.copy())
    var rng2 = default_rng(12345)
    _ = rng2.permuted(p_src, out=Optional[NDArray](p_out))
    _assert_exact(p_out, p_ref)

    keep_alive(src)
    keep_alive(dst)
    keep_alive(src2)
    keep_alive(dst2)
    keep_alive(u_src)
    keep_alive(u_dst)
    keep_alive(c_a)
    keep_alive(c_b)
    keep_alive(c_out)
    keep_alive(ma)
    keep_alive(mb)
    keep_alive(mc_out)
    keep_alive(p_src)
    keep_alive(p_out)
    raw.unsafe_free()
    mraw.unsafe_free()


# ---------------------------------------------------------------------------
# 3. P0 double-offset regressions on non-zero-offset sliced views
# ---------------------------------------------------------------------------


def _make_spd_parent(rows: Int, cols: Int) raises -> NDArray:
    """Build a diagonally dominant matrix so any square slice is SPD."""
    var sh = List[Int]()
    sh.append(rows)
    sh.append(cols)
    var a = empty(sh, F64)
    for i in range(rows):
        for j in range(cols):
            var val = Float64((i * 7 + j * 13) % 11 - 5) * 0.1
            if i == j:
                val += 20.0
            a.set_item(val, i, j)
    return a^


def _make_sym_parent(n: Int) raises -> NDArray:
    var sh = List[Int](length=2, fill=n)
    var a = empty(sh, F64)
    for i in range(n):
        for j in range(n):
            var lo = i if i < j else j
            var hi = j if i < j else i
            var val = Float64((lo * 5 + hi * 3) % 7) * 0.25
            if i == j:
                val += 10.0
            a.set_item(val, i, j)
    return a^


def test_p0_double_offset_linalg_sliced_views() raises:
    # A. Large >= 16 BLIS GEMM fast path on sliced non-zero-offset view
    # (this exact call triggered ASan heap-buffer-overflow before v1.3.1!).
    var big_a = _make_spd_parent(24, 20)
    var big_b = _make_spd_parent(20, 20)
    var a_slice = big_a[4:, :]  # offset = 4 * 20 * 8 = 640, shape (20, 20)
    assert_true(a_slice.offset() > 0)
    var mm_slice = matmul(a_slice, big_b)
    var mm_copy = matmul(a_slice.copy(), big_b)
    _assert_allclose(mm_slice, mm_copy, 1e-11)

    var dot_slice = dot(a_slice, big_b)
    var dot_copy = dot(a_slice.copy(), big_b)
    _assert_allclose(dot_slice, dot_copy, 1e-11)

    # Complex BLIS GEMM + dot + vecdot on sliced non-zero-offset view.
    var c_parent = empty(List[Int](length=2, fill=20), C128)
    for i in range(20):
        for j in range(20):
            c_parent.set_item(
                ComplexSIMD[DType.float64, 1](
                    Float64(i + 1) * 0.1, Float64(j - 5) * 0.05
                ),
                i,
                j,
            )
    var c_slice = c_parent[2:18, 2:18]  # 16x16 with non-zero offset!
    assert_true(c_slice.offset() > 0)
    _assert_allclose(
        matmul(c_slice, c_slice), matmul(c_slice.copy(), c_slice.copy()), 1e-10
    )
    _assert_allclose(
        dot(c_slice, c_slice), dot(c_slice.copy(), c_slice.copy()), 1e-10
    )
    _assert_allclose(
        vecdot(c_slice, c_slice), vecdot(c_slice.copy(), c_slice.copy()), 1e-10
    )

    # B. Small / strided / negative-stride views across all linalg routines.
    var sym_parent = _make_sym_parent(10)
    var m_view = sym_parent[2:8, 2:8]  # 6x6 SPD non-zero offset
    var m_copy = m_view.copy()
    assert_true(m_view.offset() > 0)

    var rhs_parent = _make_spd_parent(10, 4)
    var b_view = rhs_parent[2:8, 1:4]  # 6x3 non-zero offset
    var b_copy = b_view.copy()
    assert_true(b_view.offset() > 0)

    _assert_allclose(inv(m_view), inv(m_copy), 1e-11)
    _assert_allclose(solve(m_view, b_view), solve(m_copy, b_copy), 1e-11)
    _assert_allclose(cholesky(m_view), cholesky(m_copy), 1e-11)
    _assert_allclose(det(m_view), det(m_copy), 1e-9)

    var sd_v = slogdet(m_view)
    var sd_c = slogdet(m_copy)
    _assert_allclose(sd_v.sign, sd_c.sign, 1e-12)
    _assert_allclose(sd_v.logabsdet, sd_c.logabsdet, 1e-11)

    var qr_v = qr(m_view)
    var qr_c = qr(m_copy)
    _assert_allclose(qr_v.Q, qr_c.Q, 1e-11)
    _assert_allclose(qr_v.R, qr_c.R, 1e-11)

    _assert_allclose(eigvalsh(m_view), eigvalsh(m_copy), 1e-11)
    var eh_v = eigh(m_view)
    var eh_c = eigh(m_copy)
    _assert_allclose(eh_v.eigenvalues, eh_c.eigenvalues, 1e-11)

    _assert_allclose(svdvals(m_view), svdvals(m_copy), 1e-11)
    _assert_allclose(
        svdvals(m_view, hermitian=True),
        svdvals(m_copy, hermitian=True),
        1e-11,
    )
    var sv_v = svd(m_view)
    var sv_c = svd(m_copy)
    _assert_allclose(sv_v.S, sv_c.S, 1e-11)

    _assert_allclose(pinv(m_view), pinv(m_copy), 1e-10)
    # Sliced NDArray rcond / tol (non-zero offset!).
    var rc_parent = empty(List[Int](length=1, fill=4), F64)
    for i in range(4):
        rc_parent.set_item(1e-12, i)
    var rc_slice = rc_parent[2]  # 0-D non-zero offset!
    assert_true(rc_slice.offset() > 0)
    _assert_allclose(
        pinv(m_view, rc_slice), pinv(m_copy, rc_slice.copy()), 1e-10
    )
    _assert_exact(
        matrix_rank(m_view, tol=rc_slice),
        matrix_rank(m_copy, tol=rc_slice.copy()),
    )

    var ls_v = lstsq(m_view, b_view)
    var ls_c = lstsq(m_copy, b_copy)
    _assert_allclose(ls_v.x, ls_c.x, 1e-10)
    assert_equal(ls_v.rank, ls_c.rank)

    # Norms and cond on sliced non-zero-offset views.
    _assert_allclose(norm(m_view), norm(m_copy), 1e-11)
    _assert_allclose(
        norm(m_view, axis=Optional[Int](1)),
        norm(m_copy, axis=Optional[Int](1)),
        1e-11,
    )
    _assert_allclose(cond(m_view), cond(m_copy), 1e-10)
    _assert_allclose(cond(m_view, 1.0), cond(m_copy, 1.0), 1e-10)

    # Cross and matrix_power on sliced views.
    var v_parent = empty(List[Int](length=2, fill=5), F64)
    for i in range(5):
        for j in range(5):
            v_parent.set_item(Float64(i * 3 + j + 1), i, j)
    var v1 = v_parent[1:4, 2:5]
    var v2 = v_parent[2:5, 1:4]
    _assert_allclose(cross(v1, v2), cross(v1.copy(), v2.copy()), 1e-12)
    _assert_allclose(matrix_power(m_view, 2), matrix_power(m_copy, 2), 1e-10)

    # Negative-stride reversed view.
    var m_rev = m_view[::-1, ::-1]
    _assert_allclose(norm(m_rev), norm(m_rev.copy()), 1e-11)
    _assert_allclose(det(m_rev), det(m_rev.copy()), 1e-9)


def test_p0_double_offset_sorting_sliced_views() raises:
    var parent = empty(List[Int](length=1, fill=12), I64)
    var vals: List[Int] = [99, 88, 77, 5, 1, 9, 2, 8, 3, 7, 4, 6]
    for i in range(12):
        parent.set_item(vals[i], i)

    var view = parent[3:11]  # [5, 1, 9, 2, 8, 3, 7, 4], offset = 24
    assert_true(view.offset() > 0)
    var ref_copy = view.copy()

    # argsort & sort
    _assert_exact(argsort(view), argsort(ref_copy))
    _assert_exact(sort(view), sort(ref_copy))
    _assert_exact(partition(view, 3), partition(ref_copy, 3))
    _assert_exact(argpartition(view, 3), argpartition(ref_copy, 3))

    # In-place sort on sliced view must NOT corrupt prefix/suffix elements!
    var view_mut = parent[3:11]
    view_mut.sort()
    assert_equal(Int(parent.item(0).as_int64()), 99)
    assert_equal(Int(parent.item(1).as_int64()), 88)
    assert_equal(Int(parent.item(2).as_int64()), 77)
    assert_equal(Int(parent.item(11).as_int64()), 6)
    for i in range(7):
        assert_true(
            Int(view_mut.item(i).as_int64())
            <= Int(view_mut.item(i + 1).as_int64())
        )

    # searchsorted with non-zero-offset a, v, and sorter.
    var sorted_parent = empty(List[Int](length=1, fill=10), I64)
    for i in range(10):
        sorted_parent.set_item(i * 10, i)
    var a_sl = sorted_parent[2:8]  # [20, 30, 40, 50, 60, 70]
    var v_parent = empty(List[Int](length=1, fill=6), I64)
    for i in range(6):
        v_parent.set_item(15 + i * 15, i)
    var v_sl = v_parent[1:5]  # [30, 45, 60, 75]
    _assert_exact(
        searchsorted(a_sl, v_sl, "left"),
        searchsorted(a_sl.copy(), v_sl.copy(), "left"),
    )
    _assert_exact(
        searchsorted(a_sl, v_sl, "right"),
        searchsorted(a_sl.copy(), v_sl.copy(), "right"),
    )


# ---------------------------------------------------------------------------
# 4. ArrayMeta SBO (SBO_NDIM = 6) & inline NDArray layout / ABI_VERSION = 1
# ---------------------------------------------------------------------------


def _exercise_sbo_rank(
    ndim: Int, probe: Pointer[Int, MutUntrackedOrigin]
) raises:
    var shape = List[Int](length=ndim, fill=1)
    if ndim >= 1:
        shape[ndim - 1] = 3
    if ndim >= 2:
        shape[0] = 2

    var a = zeros(shape, F64)
    a.set_destructor_probe(probe)
    assert_equal(a.ndim(), ndim)
    if ndim <= SBO_NDIM:
        assert_false(Bool(a._meta._heap_dims))
    else:
        assert_true(Bool(a._meta._heap_dims))

    var t = a.transpose()
    assert_equal(t.ndim(), ndim)
    if ndim >= 2:
        assert_equal(t.shape(0), 3)
        assert_equal(t.shape(ndim - 1), 2)

    var specs = List[IndexSpec]()
    if ndim >= 1:
        specs.append(IndexSpec(SliceSpec(None, None, -1)))
    var v = a.get_view(specs)
    assert_equal(v.ndim(), ndim)

    var flat_shape = List[Int](length=1, fill=a.size())
    var r = reshape(a, flat_shape)
    assert_equal(r.ndim(), 1)
    assert_equal(r.size(), a.size())
    assert_false(Bool(r._meta._heap_dims))

    var opt = Optional[NDArray](v)
    var lst = List[NDArray]()
    lst.append(a)
    lst.append(t)
    lst.append(opt.value())
    assert_equal(len(lst), 3)
    var deep = a.copy()
    assert_equal(deep.ndim(), ndim)
    assert_equal(probe.unsafe_load(0), 0)
    keep_alive(a)
    keep_alive(lst)


def test_sbo_layout_abi_and_rank_boundaries() raises:
    assert_equal(ABI_VERSION, 1)
    assert_equal(SBO_NDIM, 6)
    assert_equal(size_of[ArrayMeta](), 120)
    assert_equal(size_of[NDArray](), 144)

    var ranks: List[Int] = [0, 1, 2, 6, 7, 8, 64]
    for idx in range(len(ranks)):
        var probe = unsafe_alloc[Int](1)
        probe.unsafe_store(0, 0)
        _exercise_sbo_rank(ranks[idx], probe)
        assert_equal(probe.unsafe_load(0), 1)
        probe.unsafe_free()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
