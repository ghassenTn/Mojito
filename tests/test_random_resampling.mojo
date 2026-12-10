"""RND-2 tests: shuffle, permutation, permuted (incl. A1 overlap safety), and choice."""

from std.collections import List
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from mojito import arange
from mojito.array import NDArray, empty
from mojito.casting import ORDER_F
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.indexing import IndexSpec, SliceSpec
from mojito.random import Generator, PCG64, Philox, default_rng


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var sh = List[Int](length=1, fill=len(vals))
    var a = empty(sh, DTypeDesc(DTypeCode.FLOAT64))
    var p = a.data_ptr().unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = a.size()
    return a^


def _mk_gen(use_philox: Bool) raises -> Generator:
    if use_philox:
        return Generator(Philox(42))
    return Generator(PCG64(42))


def _fnv1a(imm arr: NDArray) -> UInt64:
    var h = UInt64(0xCBF29CE484222325)
    var ptr = arr.data_ptr()
    var n = arr.nbytes()
    for i in range(n):
        h ^= UInt64(ptr.unsafe_load(i))
        h *= UInt64(0x100000001B3)
    _ = arr.size()
    return h


def _check_resampling_bit_exact(use_philox: Bool) raises:
    var x1 = arange(0, 100, 1, DTypeDesc(DTypeCode.INT64))
    _mk_gen(use_philox).shuffle(x1)
    var h_shuf1 = _fnv1a(x1)

    var sh46: List[Int] = [4, 6]
    var x2 = arange(0, 24, 1, DTypeDesc(DTypeCode.INT32)).reshape(sh46)
    _mk_gen(use_philox).shuffle(x2, axis=1)
    var h_shuf2 = _fnv1a(x2)

    var p1 = _mk_gen(use_philox).permutation(100)
    var h_perm1 = _fnv1a(p1)

    var orig = arange(0, 24, 1, DTypeDesc(DTypeCode.INT64)).reshape(sh46)
    var p2 = _mk_gen(use_philox).permutation(orig, axis=0)
    var h_perm2 = _fnv1a(p2)
    # Input must remain untouched
    assert_equal(orig.item_as[DType.int64](0), Int64(0))
    assert_equal(orig.item_as[DType.int64](23), Int64(23))

    var pm0 = _mk_gen(use_philox).permuted(orig)
    var h_pm0 = _fnv1a(pm0)

    var pm1 = _mk_gen(use_philox).permuted(orig, axis=1)
    var h_pm1 = _fnv1a(pm1)

    var ch1 = _mk_gen(use_philox).choice(50, size=100, replace=True)
    var h_ch1 = _fnv1a(ch1)

    var vals: List[Float64] = [10.0, 20.0, 30.0, 40.0]
    var pvals: List[Float64] = [0.1, 0.2, 0.3, 0.4]
    var s54: List[Int] = [5, 4]
    var ch2 = _mk_gen(use_philox).choice(
        _arr_f64(vals), size=s54.copy(), replace=True, p=_arr_f64(pvals)
    )
    var h_ch2 = _fnv1a(ch2)

    if not use_philox:
        assert_equal(h_shuf1, UInt64(0xFA7A9B063EEC2305))
        assert_equal(h_shuf2, UInt64(0x91361BCA51813F85))
        assert_equal(h_perm1, UInt64(0xFA7A9B063EEC2305))
        assert_equal(h_perm2, UInt64(0xD8C79D87AB26B325))
        assert_equal(h_pm0, UInt64(0x7E96E9FE86DCF325))
        assert_equal(h_pm1, UInt64(0x41DDA9ED41D9C665))
        assert_equal(h_ch1, UInt64(0x56D9710721BF6248))
        assert_equal(h_ch2, UInt64(0x401993C63384BCFF))
    else:
        assert_equal(h_shuf1, UInt64(0x59E41D4CB3588845))
        assert_equal(h_shuf2, UInt64(0xE7BB1DEE3AE04465))
        assert_equal(h_perm1, UInt64(0x59E41D4CB3588845))
        assert_equal(h_perm2, UInt64(0xD7CB01AED8DD8325))
        assert_equal(h_pm0, UInt64(0x35289DAE2CF378E5))
        assert_equal(h_pm1, UInt64(0x0D1E228F97BE60C5))
        assert_equal(h_ch1, UInt64(0x0B92AB11BD0AC444))
        assert_equal(h_ch2, UInt64(0xAC8C423112E21F0F))


def test_resampling_bit_exact() raises:
    """Verify bit-exact parity for shuffle, permutation, permuted, and choice.
    """
    _check_resampling_bit_exact(False)
    _check_resampling_bit_exact(True)


def test_permuted_layout_and_a1_overlap_safety() raises:
    """Verify K-order preservation, out=a in-place, and A1 partial/transposed overlap staging.
    """
    var sh44: List[Int] = [4, 4]
    var a_f = (
        arange(0, 16, 1, DTypeDesc(DTypeCode.INT64))
        .reshape(sh44)
        .deep_copy(ORDER_F)
    )
    var pm_f = default_rng(11).permuted(a_f, axis=0)
    assert_true(pm_f.flags_f())
    assert_false(pm_f.flags_c())

    # Exact in-place alias: permuted(a, out=a)
    var a_ip = arange(0, 16, 1, DTypeDesc(DTypeCode.INT64)).reshape(sh44)
    var ret_ip = default_rng(11).permuted(a_ip, axis=1, out=a_ip)
    assert_equal(Int(ret_ip.data_ptr()), Int(a_ip.data_ptr()))
    # Every row must still be a permutation of its original 4 elements
    for r in range(4):
        var seen = List[Bool](length=4, fill=False)
        for c in range(4):
            var v = Int(a_ip.item_as[DType.int64](r * 4 + c)) - r * 4
            assert_true(v >= 0 and v < 4)
            assert_false(seen[v])
            seen[v] = True

    # Amendment A1: overlapping slice view permuted(a[:, 0:3], out=a[:, 1:4])
    var base = arange(0, 16, 1, DTypeDesc(DTypeCode.INT64)).reshape(sh44)
    var specs_src = List[IndexSpec]()
    specs_src.append(IndexSpec(SliceSpec(None, None, None)))
    specs_src.append(IndexSpec(SliceSpec(0, 3, 1)))
    var src_v = base.get_view(specs_src)
    var specs_dst = List[IndexSpec]()
    specs_dst.append(IndexSpec(SliceSpec(None, None, None)))
    specs_dst.append(IndexSpec(SliceSpec(1, 4, 1)))
    var dst_v = base.get_view(specs_dst)
    _ = default_rng(99).permuted(src_v, axis=1, out=dst_v)
    # Row r of dst_v must contain a permutation of {4r, 4r+1, 4r+2} — zero corruption!
    for r in range(4):
        var seen = List[Bool](length=3, fill=False)
        for c in range(3):
            var v = Int(base.item_as[DType.int64](r * 4 + (c + 1))) - r * 4
            assert_true(v >= 0 and v < 3)
            assert_false(seen[v])
            seen[v] = True

    # Amendment A1: transposed overlap permuted(a, out=a.T)
    var base_t = arange(0, 16, 1, DTypeDesc(DTypeCode.INT64)).reshape(sh44)
    var t_view = base_t.transpose()
    _ = default_rng(123).permuted(base_t, out=t_view)
    var seen16 = List[Bool](length=16, fill=False)
    for idx in range(16):
        var v = Int(base_t.item_as[DType.int64](idx))
        assert_true(v >= 0 and v < 16)
        assert_false(seen16[v])
        seen16[v] = True


def test_choice_all_modes_and_nd_axis() raises:
    """Verify replace=False (unweighted, sparse, weighted), N-D axis gathering, and empty draws.
    """
    var rng = default_rng(42)

    # Mode 3: replace=False, unweighted, small population (all unique)
    var c_norep = rng.choice(20, size=15, replace=False)
    assert_equal(c_norep.size(), 15)
    var seen = List[Bool](length=20, fill=False)
    for i in range(15):
        var v = Int(c_norep.item_as[DType.int64](i))
        assert_true(v >= 0 and v < 20)
        assert_false(seen[v])
        seen[v] = True

    # Mode 3 sparse O(k) path: pop_size = 10^8, size = 10
    var c_sparse = rng.choice(100000000, size=10, replace=False)
    assert_equal(c_sparse.size(), 10)
    for i in range(10):
        var vi = c_sparse.item_as[DType.int64](i)
        assert_true(vi >= 0 and vi < 100000000)
        for j in range(i + 1, 10):
            assert_true(vi != c_sparse.item_as[DType.int64](j))

    # Mode 4: replace=False, weighted with zeros in p (must never draw 0-prob indices)
    var pvals: List[Float64] = [0.0, 0.5, 0.0, 0.3, 0.2]
    var c_wp = rng.choice(5, size=3, replace=False, p=_arr_f64(pvals))
    assert_equal(c_wp.size(), 3)
    var seen5 = List[Bool](length=5, fill=False)
    for i in range(3):
        var v = Int(c_wp.item_as[DType.int64](i))
        assert_true(v == 1 or v == 3 or v == 4)
        assert_false(seen5[v])
        seen5[v] = True

    # N-D array choice along axis=1: shape (2, 4, 3) -> size=(2, 2) -> (2, 2, 2, 3)
    var sh243: List[Int] = [2, 4, 3]
    var a3d = arange(0, 24, 1, DTypeDesc(DTypeCode.FLOAT32)).reshape(sh243)
    var sz22: List[Int] = [2, 2]
    var g3d = rng.choice(a3d, size=sz22.copy(), replace=True, axis=1)
    assert_equal(g3d.ndim(), 4)
    assert_equal(g3d.shape(0), 2)
    assert_equal(g3d.shape(1), 2)
    assert_equal(g3d.shape(2), 2)
    assert_equal(g3d.shape(3), 3)
    assert_true(g3d.dtype().code == DTypeCode.FLOAT32)

    # Empty sample size with pop_size=0 is allowed when p=None
    var empty_c = rng.choice(0, size=0)
    assert_equal(empty_c.size(), 0)
    assert_true(empty_c.dtype().code == DTypeCode.INT64)

    # 16-byte complex128 shuffle preserves all pairs
    var sh5: List[Int] = [5]
    var c128 = empty(sh5, DTypeDesc(DTypeCode.COMPLEX128))
    var cp = c128.data_ptr().unsafe_bitcast[Float64]()
    for i in range(5):
        cp.unsafe_store(2 * i, Float64(i))
        cp.unsafe_store(2 * i + 1, Float64(i * 10))
    rng.shuffle(c128)
    var seen5c = List[Bool](length=5, fill=False)
    for i in range(5):
        var re = Int(cp.unsafe_load(2 * i))
        var im = Int(cp.unsafe_load(2 * i + 1))
        assert_equal(im, re * 10)
        assert_false(seen5c[re])
        seen5c[re] = True
    _ = c128.size()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
