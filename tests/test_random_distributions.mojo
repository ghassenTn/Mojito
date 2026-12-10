"""RND-2 tests: Lemire integers (all 9 dtypes) and scientific distributions."""

from std.collections import List
from std.math import isinf, isnan
from std.testing import TestSuite, assert_equal, assert_true

from mojito import arange
from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random import Generator, PCG64, Philox, default_rng


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var sh = List[Int](length=1, fill=len(vals))
    var a = empty(sh, DTypeDesc(DTypeCode.FLOAT64))
    var p = a.data_ptr().unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = a.size()
    return a^


def _arr_i64(imm vals: List[Int]) raises -> NDArray:
    var sh = List[Int](length=1, fill=len(vals))
    var a = empty(sh, DTypeDesc(DTypeCode.INT64))
    var p = a.data_ptr().unsafe_bitcast[Int64]()
    for i in range(len(vals)):
        p.unsafe_store(i, Int64(vals[i]))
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


def _check_integers_for_bg(use_philox: Bool) raises:
    var h_bool = _fnv1a(
        _mk_gen(use_philox).integers(0, 2, 500, DTypeDesc(DTypeCode.BOOL))
    )
    var h_bool_ep = _fnv1a(
        _mk_gen(use_philox).integers(0, 1, 500, DTypeDesc(DTypeCode.BOOL), True)
    )
    var h_i8 = _fnv1a(
        _mk_gen(use_philox).integers(-100, 100, 500, DTypeDesc(DTypeCode.INT8))
    )
    var h_u8 = _fnv1a(
        _mk_gen(use_philox).integers(
            0, 255, 500, DTypeDesc(DTypeCode.UINT8), True
        )
    )
    var h_i16 = _fnv1a(
        _mk_gen(use_philox).integers(
            -30000, 30000, 500, DTypeDesc(DTypeCode.INT16)
        )
    )
    var h_u16 = _fnv1a(
        _mk_gen(use_philox).integers(
            10, 60000, 500, DTypeDesc(DTypeCode.UINT16), True
        )
    )
    var h_i32 = _fnv1a(
        _mk_gen(use_philox).integers(
            -1000000, 1000000, 500, DTypeDesc(DTypeCode.INT32)
        )
    )
    var h_u32 = _fnv1a(
        _mk_gen(use_philox).integers(
            0, 4000000000, 500, DTypeDesc(DTypeCode.UINT32)
        )
    )
    var h_i64_s = _fnv1a(
        _mk_gen(use_philox).integers(-50, 50, 500, DTypeDesc(DTypeCode.INT64))
    )
    var h_i64_p2 = _fnv1a(
        _mk_gen(use_philox).integers(0, 256, 500, DTypeDesc(DTypeCode.INT64))
    )
    var huge = 1 << 60
    var h_i64_h = _fnv1a(
        _mk_gen(use_philox).integers(
            -huge, huge, 500, DTypeDesc(DTypeCode.INT64)
        )
    )
    var h_u64_f = _fnv1a(
        _mk_gen(use_philox).integers(
            UInt64(0),
            UInt64(0xFFFFFFFFFFFFFFFF),
            500,
            DTypeDesc(DTypeCode.UINT64),
            True,
        )
    )
    var h_u64_c = _fnv1a(
        _mk_gen(use_philox).integers(
            UInt64(123),
            UInt64(123),
            500,
            DTypeDesc(DTypeCode.UINT64),
            True,
        )
    )

    if not use_philox:
        assert_equal(h_bool, UInt64(0xA64A71D5BF285716))
        assert_equal(h_bool_ep, UInt64(0xA64A71D5BF285716))
        assert_equal(h_i8, UInt64(0x7B9EC3F5FD766157))
        assert_equal(h_u8, UInt64(0xA45440FD9991F2E1))
        assert_equal(h_i16, UInt64(0x9DFCDE12B63338B2))
        assert_equal(h_u16, UInt64(0x2CB0DD4AE29EDD50))
        assert_equal(h_i32, UInt64(0x3B1A246F45D7591D))
        assert_equal(h_u32, UInt64(0x7079310171FB4E06))
        assert_equal(h_i64_s, UInt64(0x58CFBCD75735824B))
        assert_equal(h_i64_p2, UInt64(0xF44528E623BE1802))
        assert_equal(h_i64_h, UInt64(0xF7FBA1B3E4498FC6))
        assert_equal(h_u64_f, UInt64(0x7ACA55EB30560924))
        assert_equal(h_u64_c, UInt64(0x00105A89DF78FDE5))
    else:
        assert_equal(h_bool, UInt64(0xB32EFEF5C63BCD7F))
        assert_equal(h_bool_ep, UInt64(0xB32EFEF5C63BCD7F))
        assert_equal(h_i8, UInt64(0x53DB204FA1EBC7CF))
        assert_equal(h_u8, UInt64(0xD910F61F07CD07EA))
        assert_equal(h_i16, UInt64(0x7B2120E2C539D653))
        assert_equal(h_u16, UInt64(0xF2F304D50F36D090))
        assert_equal(h_i32, UInt64(0x853D414211250E76))
        assert_equal(h_u32, UInt64(0x216C5AAF269358BF))
        assert_equal(h_i64_s, UInt64(0xFBE2DA2EE118FA10))
        assert_equal(h_i64_p2, UInt64(0xE0A382D3C122204A))
        assert_equal(h_i64_h, UInt64(0xFF7A7B72EC59E73A))
        assert_equal(h_u64_f, UInt64(0x76BFAEACFDA8D28B))
        assert_equal(h_u64_c, UInt64(0x00105A89DF78FDE5))


def test_integers_all_dtypes_and_broadcast() raises:
    """Verify bit-exact Lemire integers across all 9 dtypes for PCG64 and Philox.
    """
    _check_integers_for_bg(False)
    _check_integers_for_bg(True)

    # N-D broadcasting
    var rng = default_rng(42)
    var lo_vals: List[Int] = [0, 10]
    var lo_sh: List[Int] = [2, 1]
    var lo = _arr_i64(lo_vals).reshape(lo_sh)
    var hi_vals: List[Int] = [15, 20, 30]
    var hi = _arr_i64(hi_vals)
    var bc = rng.integers(lo, hi, dtype=DTypeDesc(DTypeCode.INT32))
    assert_equal(bc.ndim(), 2)
    assert_equal(bc.shape(0), 2)
    assert_equal(bc.shape(1), 3)
    assert_equal(_fnv1a(bc), UInt64(0xF2356BE023A0BB81))

    # Convenience keyword-only size overload: integers(10, size=5)
    var r2 = default_rng(7)
    var z = r2.integers(10, size=5)
    assert_equal(z.size(), 5)
    for i in range(5):
        var v = z.item_as[DType.int64](i)
        assert_true(v >= 0 and v < 10)


def _check_scientific_for_bg(use_philox: Bool) raises:
    var f32 = DTypeDesc(DTypeCode.FLOAT32)
    var h_sg05 = _fnv1a(_mk_gen(use_philox).standard_gamma(0.5, 200))
    var h_sg10 = _fnv1a(_mk_gen(use_philox).standard_gamma(1.0, 200))
    var h_sg25 = _fnv1a(_mk_gen(use_philox).standard_gamma(2.5, 200))
    var h_sg05_f = _fnv1a(_mk_gen(use_philox).standard_gamma(0.5, 200, f32))
    var h_sg25_f = _fnv1a(_mk_gen(use_philox).standard_gamma(2.5, 200, f32))
    var h_gam = _fnv1a(_mk_gen(use_philox).gamma(2.5, 1.5, 200))
    var h_b05 = _fnv1a(_mk_gen(use_philox).beta(0.5, 0.5, 200))
    var h_b25 = _fnv1a(_mk_gen(use_philox).beta(2.0, 5.0, 200))
    var h_btiny = _fnv1a(_mk_gen(use_philox).beta(1e-5, 1e-5, 200))
    var h_chi = _fnv1a(_mk_gen(use_philox).chisquare(3.0, 200))
    var h_bin1 = _fnv1a(_mk_gen(use_philox).binomial(10, 0.3, 200))
    var h_bin2 = _fnv1a(_mk_gen(use_philox).binomial(10, 0.8, 200))
    var h_bin3 = _fnv1a(_mk_gen(use_philox).binomial(100, 0.5, 200))
    var h_bin4 = _fnv1a(_mk_gen(use_philox).binomial(1000, 0.23, 200))
    var h_bin5 = _fnv1a(_mk_gen(use_philox).binomial(1000, 0.77, 200))
    var h_p1 = _fnv1a(_mk_gen(use_philox).poisson(3.5, 200))
    var h_p2 = _fnv1a(_mk_gen(use_philox).poisson(25.0, 200))
    var h_p3 = _fnv1a(_mk_gen(use_philox).poisson(1000.0, 200))

    if not use_philox:
        assert_equal(h_sg05, UInt64(0x5F2EA38EA9ECA963))
        assert_equal(h_sg10, UInt64(0x08ACAD49699EED63))
        assert_equal(h_sg25, UInt64(0x0B8D6E779A59C0CE))
        assert_equal(h_sg05_f, UInt64(0xCDD8A9AB5E87EE07))
        assert_equal(h_sg25_f, UInt64(0x53CFE2E8EB506361))
        assert_equal(h_gam, UInt64(0xA29046C69B8EA074))
        assert_equal(h_b05, UInt64(0x960458D8DB6D7902))
        assert_equal(h_b25, UInt64(0x195E159E6C011E42))
        assert_equal(h_btiny, UInt64(0xAC909F1BA9446797))
        assert_equal(h_chi, UInt64(0x5CA65303F132BB33))
        assert_equal(h_bin1, UInt64(0x1685724993903DE5))
        assert_equal(h_bin2, UInt64(0xB48DD0774F64090A))
        assert_equal(h_bin3, UInt64(0xB6B097DECBF8F74F))
        assert_equal(h_bin4, UInt64(0x25DEFC3A0B159BF6))
        assert_equal(h_bin5, UInt64(0xAD9982D829B33D22))
        assert_equal(h_p1, UInt64(0xEF3BCB7E06834F67))
        assert_equal(h_p2, UInt64(0xC126AAF83C9BA3BC))
        assert_equal(h_p3, UInt64(0xFB068ACF8A468686))
    else:
        assert_equal(h_sg05, UInt64(0xAE3A8812CAC0B7F1))
        assert_equal(h_sg10, UInt64(0x202AD3714C84D0BF))
        assert_equal(h_sg25, UInt64(0xDB4AE242B77018AE))
        assert_equal(h_sg05_f, UInt64(0x2E02EED6BEB87CCA))
        assert_equal(h_sg25_f, UInt64(0x6E8FCDD094AF128E))
        assert_equal(h_gam, UInt64(0x0ABA9B57F19E9B59))
        assert_equal(h_b05, UInt64(0x6476766E54E2028F))
        assert_equal(h_b25, UInt64(0x3AD7C9C6F1593E1E))
        assert_equal(h_btiny, UInt64(0x9C19986A45C8CE72))
        assert_equal(h_chi, UInt64(0x3281EC07F254C94B))
        assert_equal(h_bin1, UInt64(0x59F560048AEE8121))
        assert_equal(h_bin2, UInt64(0x26A1326A428EFB69))
        assert_equal(h_bin3, UInt64(0x2FE6D03CCC154BED))
        assert_equal(h_bin4, UInt64(0xE38D7353D99AF6D0))
        assert_equal(h_bin5, UInt64(0x510C731BA1B37880))
        assert_equal(h_p1, UInt64(0xF21EDF19C665E449))
        assert_equal(h_p2, UInt64(0xF84EBF428E91EC41))
        assert_equal(h_p3, UInt64(0x65FFC9E192EC9098))


def test_scientific_distributions_bit_exact() raises:
    """Verify bit-exact parity for gamma, beta, chisquare, binomial, and poisson.
    """
    _check_scientific_for_bg(False)
    _check_scientific_for_bg(True)


def test_scientific_edge_cases_out_and_broadcast() raises:
    """Verify NaN/Inf/zero edge cases, standard_gamma out=, and array broadcasts.
    """
    var rng = default_rng(42)
    var nan_v = Float64(0.0) / Float64(0.0)
    var inf_v = Float64(1.0) / Float64(0.0)

    assert_equal(rng.standard_gamma(0.0).item_as[DType.float64](0), 0.0)
    assert_true(isnan(rng.standard_gamma(nan_v).item_as[DType.float64](0)))
    assert_true(isinf(rng.standard_gamma(inf_v).item_as[DType.float64](0)))
    assert_true(isnan(rng.gamma(0.0, inf_v).item_as[DType.float64](0)))
    assert_true(isnan(rng.beta(nan_v, 1.0).item_as[DType.float64](0)))
    assert_true(isnan(rng.beta(inf_v, 1.0).item_as[DType.float64](0)))
    assert_equal(rng.beta(1.0, inf_v).item_as[DType.float64](0), 0.0)
    assert_true(isnan(rng.chisquare(nan_v).item_as[DType.float64](0)))
    assert_equal(rng.binomial(0, 0.5).item_as[DType.int64](0), Int64(0))
    assert_equal(rng.binomial(10, 0.0).item_as[DType.int64](0), Int64(0))
    assert_equal(rng.binomial(10, 1.0).item_as[DType.int64](0), Int64(10))
    assert_equal(rng.poisson(0.0).item_as[DType.int64](0), Int64(0))

    # standard_gamma with C-contiguous out= and broadcast array shape
    var sh_vals: List[Float64] = [1.0, 2.0]
    var sh_arr = _arr_f64(sh_vals)
    var out_sh: List[Int] = [2, 2]
    var out_buf = empty(out_sh, DTypeDesc(DTypeCode.FLOAT64))
    var ret = default_rng(42).standard_gamma(sh_arr, out=out_buf)
    assert_equal(Int(ret.data_ptr()), Int(out_buf.data_ptr()))
    assert_equal(ret.shape(0), 2)
    assert_equal(ret.shape(1), 2)
    for i in range(4):
        assert_true(ret.item_as[DType.float64](i) > 0.0)

    # Broadcast array params across gamma, beta, chisquare, binomial, poisson
    var p_vals: List[Float64] = [0.2, 0.5, 0.8]
    var p_arr = _arr_f64(p_vals)
    var n_arr = arange(10, 40, 10, DTypeDesc(DTypeCode.INT32))
    var b_out = default_rng(42).binomial(n_arr, p_arr)
    assert_true(b_out.dtype().code == DTypeCode.INT64)
    assert_equal(b_out.size(), 3)
    for i in range(3):
        var v = b_out.item_as[DType.int64](i)
        assert_true(v >= 0 and v <= Int64(10 * (i + 1)))

    var lam_vals: List[Float64] = [0.0, 2.0, 15.0]
    var p_out = default_rng(42).poisson(_arr_f64(lam_vals))
    assert_equal(p_out.item_as[DType.int64](0), Int64(0))
    assert_true(p_out.item_as[DType.int64](2) >= 0)

    var beta_out = default_rng(42).beta(p_arr, 2.0)
    assert_equal(beta_out.size(), 3)
    for i in range(3):
        var v = beta_out.item_as[DType.float64](i)
        assert_true(v >= 0.0 and v <= 1.0)

    var chi_out = default_rng(42).chisquare(_arr_f64(sh_vals))
    assert_equal(chi_out.size(), 2)
    assert_true(chi_out.item_as[DType.float64](0) > 0.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
